use super::*;
use crate::{file_io, gpu};
use cubecl::std::tensor::TensorHandle;
use safetensors::{Dtype, SafeTensors};
use std::{fs::File, ops::Range};

mod gguf;

struct Weight {
    shape: Vec<usize>,
    kind: u32,
    range: Range<usize>,
}

pub(super) enum FromWeights {
    Safetensors,
    Gguf,
}

impl SimplePluginCommand for FromWeights {
    type Plugin = MatrixPlugin;

    fn name(&self) -> &str {
        match self {
            Self::Safetensors => "vulkan matrix from-safetensors",
            Self::Gguf => "vulkan matrix from-gguf",
        }
    }

    fn description(&self) -> &str {
        match self {
            Self::Safetensors => "Load one named F32/F64 tensor from a Safetensors file.",
            Self::Gguf => "Load one named F32/F64/Q8_0 tensor from little-endian GGUF v3.",
        }
    }

    fn extra_description(&self) -> &str {
        "Do not modify or truncate the file while loading or while a shared value is in use."
    }

    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .input_output_type(Type::Nothing, Type::Custom("vulkan matrix".into()))
            .required("path", SyntaxShape::Filepath, "Model file.")
            .required("name", SyntaxShape::String, "Exact tensor name.")
            .named(
                "device",
                SyntaxShape::String,
                "GPU selector (dN or iN).",
                None,
            )
            .switch(
                "shared",
                "Share an aligned F32/F64 mapping read-only.",
                None,
            )
    }

    fn run(
        &self,
        plugin: &MatrixPlugin,
        engine: &EngineInterface,
        call: &EvaluatedCall,
        _input: &Value,
    ) -> Result<Value, LabeledError> {
        let device: String = call
            .get_flag("device")?
            .ok_or_else(|| error("--device is required; select dN or iN", call.head))?;
        let gpu = plugin.device(&device, call.head)?;
        let file = File::open(file_commands::path(engine, call)?)
            .map_err(|e| error(e.to_string(), call.head))?;
        let name = call.req::<String>(1)?;
        let (tensor, dtype) = self
            .load(&gpu, file, &name, call.has_flag("shared")?)
            .map_err(|e| error(e.to_string(), call.head))?;
        plugin.register(engine, gpu, tensor, &device, dtype, call.head)
    }
}

impl FromWeights {
    fn load(
        &self,
        gpu: &Gpu,
        file: File,
        name: &str,
        shared: bool,
    ) -> gpu::Result<(TensorHandle, &'static str)> {
        // The command requires an unchanged file for the lifetime of each mapping.
        let data = unsafe { memmap2::Mmap::map(&file)? };
        let Weight { shape, kind, range } = match self {
            Self::Safetensors => safetensors(&data, name)?,
            Self::Gguf => gguf::read(&data, name)?,
        };
        let dtype = match kind {
            0 => f32::cube_type(),
            28 => f64::cube_type(),
            8 if shared => return Err("Q8_0 does not support --shared".into()),
            8 => return Ok((quantized::pack(gpu, &shape, &data[range])?, "q8_0")),
            _ => return Err("unsupported weight dtype".into()),
        };
        drop(data);
        let layout = file_io::Layout {
            shape,
            dtype,
            offset: range.start,
            bytes: range.len(),
        };
        let tensor = file_io::load_layout(gpu, file, layout, shared)?;
        let dtype = describe_dtype(&tensor);
        Ok((tensor, dtype))
    }
}

fn safetensors(data: &[u8], name: &str) -> gpu::Result<Weight> {
    let (header, metadata) = SafeTensors::read_metadata(data)?;
    let info = metadata.info(name).ok_or("tensor name not found")?;
    let start = 8 + header;
    let (lo, hi) = info.data_offsets;
    Ok(Weight {
        shape: info.shape.clone(),
        kind: match info.dtype {
            Dtype::F32 => 0,
            Dtype::F64 => 28,
            _ => return Err("expected Safetensors F32 or F64".into()),
        },
        range: start + lo..start + hi,
    })
}
