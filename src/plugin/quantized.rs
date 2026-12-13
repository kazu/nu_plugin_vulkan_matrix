use super::*;
use crate::gpu::Result as GpuResult;
use cubecl::{bytes::Bytes, prelude::*, std::tensor::TensorHandle};
use nu_protocol::Type;

// One f32 scale and eight words of packed signed bytes per 32 weights.
pub(super) fn pack(gpu: &Gpu, shape: &[usize], data: &[u8]) -> GpuResult<TensorHandle> {
    let &[rows, width] = shape else {
        return Err("expected a Q8_0 matrix".into());
    };
    // FromWeights::load passes the exact range validated by gguf::read:
    // nonempty rows of complete 32-weight blocks, each occupying 34 bytes.
    let blocks = data.len() / 34;
    let bytes = blocks.checked_mul(36).ok_or("packed size overflow")?;
    if bytes as u64 > gpu.client.properties().memory.max_page_size {
        return Err("packed weights exceed the device allocation limit".into());
    }
    let mut packed = Vec::with_capacity(bytes);
    for block in data.chunks_exact(34) {
        packed.extend_from_slice(
            &half::f16::from_le_bytes([block[0], block[1]])
                .to_f32()
                .to_le_bytes(),
        );
        packed.extend_from_slice(&block[2..]);
    }
    Ok(TensorHandle::new_contiguous(
        vec![rows, width / 32 * 9],
        gpu.client.create(Bytes::from_elems(packed)),
        u32::cube_type(),
    ))
}

#[cube(launch, address_type = "dynamic")]
fn project(x: &Tensor<f32>, w: &Tensor<u32>, out: &mut Tensor<f32>) {
    let pos = ABSOLUTE_POS;
    if pos < out.len() {
        let row = pos / w.shape(0);
        let start = (pos % w.shape(0)) * w.shape(1);
        let mut sum = 0.0_f32;
        for b in 0..w.shape(1) / 9 {
            let offset = start + b * 9;
            let mut dot = 0.0_f32;
            for group in 0..8 {
                let word = w[offset + group + 1];
                #[unroll]
                for i in 0..4 {
                    let byte = (word >> ((i as u32) * 8)) & 255u32;
                    let q = ((byte ^ 128u32) as i32) - 128;
                    let col = b * 32 + group * 4 + i;
                    dot += x[row * x.stride(0) + col * x.stride(1)] * (q as f32);
                }
            }
            sum += dot * f32::reinterpret(w[offset]);
        }
        out[pos] = sum;
    }
}

pub(super) struct Q8Multiply;
impl SimplePluginCommand for Q8Multiply {
    type Plugin = MatrixPlugin;
    fn name(&self) -> &str {
        "vulkan matrix q8-multiply"
    }
    fn description(&self) -> &str {
        "Project an f32 vector or matrix against rows of a resident GGUF Q8_0 weight matrix."
    }
    fn signature(&self) -> Signature {
        let ty = Type::Custom("vulkan matrix".into());
        Signature::build(SimplePluginCommand::name(self))
            .input_output_type(ty.clone(), ty)
            .required("rhs", SyntaxShape::Any, "Q8_0 weights [output, input].")
    }
    fn run(
        &self,
        plugin: &MatrixPlugin,
        engine: &EngineInterface,
        call: &EvaluatedCall,
        input: &Value,
    ) -> Result<Value, LabeledError> {
        let span = call.head;
        let (a, weights) = {
            let held = plugin
                .resources
                .lock()
                .map_err(|e| error(e.to_string(), span))?;
            (held.get(input, span)?, held.lookup(&call.req(0)?, span)?)
        };
        let w = &weights.tensor;
        let mut x = a.tensor.clone();
        if x.shape().len() == 1 {
            x.metadata.shape.insert(0, 1);
            x.metadata.strides.insert(0, 0);
        }
        if x.shape().len() != 2
            || x.dtype != f32::cube_type()
            || w.dtype != u32::cube_type()
            || a.device != weights.device
            || x.shape()[1] != crate::resident::q8_width(w.shape()[1])
        {
            return Err(error(
                "expected matching f32 input and Q8_0 weights on the same device",
                span,
            ));
        }
        let mut shape = a.tensor.shape().to_vec();
        let last = shape.len() - 1;
        shape[last] = w.shape()[0];
        let size = crate::layout::count_elements(&shape).map_err(|e| error(e.to_string(), span))?;
        let client = &a.gpu.client;
        if size as u64 > client.properties().memory.max_page_size / 4 {
            return Err(error("projection exceeds device allocation limit", span));
        }
        let output = TensorHandle::new_contiguous(shape, client.empty(size * 4), x.dtype);
        if size > 0 {
            let dim = CubeDim::new(client, size);
            let count = cubecl::calculate_cube_count_elemwise(client, size, dim);
            let address = x
                .required_address_type()
                .max(w.required_address_type())
                .max(output.required_address_type());
            project::launch(
                client,
                count,
                dim,
                address,
                x.into_arg(),
                w.clone().into_arg(),
                output.clone().into_arg(),
            );
        }
        plugin.register(engine, a.gpu.clone(), output, &a.device, "f32", span)
    }
}
