use super::*;
use cubecl::{prelude::*, std::tensor::TensorHandle};
use nu_protocol::Type;

pub(super) enum Select {
    Argmax,
    TopK,
}

impl SimplePluginCommand for Select {
    type Plugin = MatrixPlugin;

    fn name(&self) -> &str {
        match self {
            Self::Argmax => "vulkan matrix argmax",
            Self::TopK => "vulkan matrix top-k",
        }
    }

    fn description(&self) -> &str {
        match self {
            Self::Argmax => "Return the first index of the largest non-NaN vector element.",
            Self::TopK => {
                "Return indices by descending value, skipping NaNs and breaking ties by lower index."
            }
        }
    }

    fn signature(&self) -> Signature {
        let sig = Signature::build(SimplePluginCommand::name(self));
        let input = Type::Custom("vulkan matrix".into());
        match self {
            Self::Argmax => sig.input_output_type(input, Type::Int),
            Self::TopK => sig
                .input_output_type(input, Type::List(Box::new(Type::Int)))
                .required("k", SyntaxShape::Int, "Number of indices to return."),
        }
    }

    fn run(
        &self,
        plugin: &MatrixPlugin,
        _engine: &EngineInterface,
        call: &EvaluatedCall,
        input: &Value,
    ) -> Result<Value, LabeledError> {
        let span = call.head;
        let held = plugin.held(input, span)?;
        let tensor = &held.tensor;
        let [len] = tensor.shape().as_slice() else {
            return Err(error("selection requires a 1D vector", span));
        };
        let k: usize = match self {
            Self::Argmax => 1,
            Self::TopK => call.req(0)?,
        };
        if !(1..=*len).contains(&k) || *len > u32::MAX as usize {
            return Err(error("require 1 <= k <= vector length <= 4294967295", span));
        }
        let client = &held.gpu.client;
        let handle = client.empty(k * size_of::<u32>());
        let output = TensorHandle::new_contiguous(vec![k], handle, u32::cube_type());
        select_indices::launch(
            client,
            CubeCount::new_single(),
            CubeDim::new_1d(WIDTH as u32),
            tensor.required_address_type(),
            tensor.clone().into_arg(),
            output.clone().into_arg(),
            tensor.dtype,
        );
        let bytes = client
            .read_one(output.handle)
            .map_err(|e| error(e.to_string(), span))?;
        let ids = u32::from_bytes(&bytes);
        if ids[k - 1] as usize == *len {
            return Err(error("not enough non-NaN elements", span));
        }
        let value = |id: u32| Value::int(id.into(), span);
        Ok(match self {
            Self::Argmax => value(ids[0]),
            Self::TopK => Value::list(ids.iter().copied().map(value).collect(), span),
        })
    }
}

const WIDTH: usize = 128;

#[cube]
fn precedes<F: Float>(a: F, i: u32, b: F, j: u32) -> bool {
    a > b || (a == b && i < j)
}

#[cube(launch, address_type = "dynamic")]
fn select_indices<F: Float>(
    input: &Tensor<F>,
    output: &mut Tensor<u32>,
    #[define(F)] _dtype: ElemType,
) {
    let lane = UNIT_POS as usize;
    let mut scores = Shared::new_slice(WIDTH);
    let mut ids = Shared::new_slice(WIDTH);
    let mut previous = 0u32;
    let mut limit = F::new(0.0f32);
    for rank in 0..output.len() {
        // NaNs never win an ordered comparison. Even -inf beats the sentinel.
        let mut best = F::cast_from(f32::reinterpret(0xff80_0000u32));
        let mut id = input.len() as u32;
        let mut i = lane;
        while i < input.len() {
            let x = input[i * input.stride(0)];
            let index = i as u32;
            if (rank == 0 || precedes::<F>(limit, previous, x, index))
                && precedes::<F>(x, index, best, id)
            {
                best = x;
                id = index;
            }
            i += CUBE_DIM as usize;
        }
        scores[lane] = best;
        ids[lane] = id;
        sync_cube();
        let mut step = CUBE_DIM as usize / 2;
        while step > 0 {
            if lane < step {
                let rhs = lane + step;
                if precedes::<F>(scores[rhs], ids[rhs], scores[lane], ids[lane]) {
                    scores[lane] = scores[rhs];
                    ids[lane] = ids[rhs];
                }
            }
            sync_cube();
            step /= 2;
        }
        limit = scores[0];
        previous = ids[0];
        if lane == 0 {
            output[rank] = previous;
        }
        sync_cube();
    }
}
