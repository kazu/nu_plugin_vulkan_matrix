use super::*;
use std::path::PathBuf;

pub(super) fn path(
    engine: &EngineInterface,
    call: &EvaluatedCall,
) -> Result<PathBuf, LabeledError> {
    let path = PathBuf::from(call.req::<String>(0)?);
    Ok(if path.is_absolute() {
        path
    } else {
        PathBuf::from(engine.get_current_dir()?).join(path)
    })
}

fn region(call: &EvaluatedCall, other: &str) -> Result<Option<(usize, usize)>, LabeledError> {
    match (call.get_flag("start")?, call.get_flag(other)?) {
        (None, None) => Ok(None),
        (Some(start), Some(n)) => Ok(Some((start, n))),
        _ => Err(error(
            format!("specify --start and --{other} together"),
            call.head,
        )),
    }
}

pub(super) struct NpyChunks;
impl SimplePluginCommand for NpyChunks {
    type Plugin = MatrixPlugin;
    fn name(&self) -> &str {
        "vulkan matrix npy-chunks"
    }
    fn description(&self) -> &str {
        "List first-axis ranges of a NumPy file as start, rows and total."
    }
    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .input_output_type(Type::Nothing, Type::table())
            .required("path", SyntaxShape::Filepath, "NumPy .npy input file.")
            .named("rows", SyntaxShape::Int, "Maximum rows per chunk.", None)
            .named(
                "limit",
                SyntaxShape::Int,
                "Return at most this many ranges (1 to 65536).",
                None,
            )
            .named(
                "start",
                SyntaxShape::Int,
                "First row, starting at zero.",
                None,
            )
    }
    fn run(
        &self,
        _plugin: &MatrixPlugin,
        engine: &EngineInterface,
        call: &EvaluatedCall,
        _input: &Value,
    ) -> Result<Value, LabeledError> {
        let span = call.head;
        let rows = call
            .get_flag("rows")?
            .ok_or_else(|| error("--rows is required", span))?;
        let start = call.get_flag("start")?.unwrap_or_default();
        let chunks = crate::file_io::chunks(&path(engine, call)?, rows, start)
            .map_err(|e| error(e.to_string(), span))?;
        // Finish the plugin call before Nu uses this plugin again in each/reduce.
        // A live output stream pins the workers that release resident values.
        let limit = call.get_flag::<usize>("limit")?;
        if !matches!(limit, None | Some(1..=65536)) || (limit.is_none() && chunks.len() > 65536) {
            return Err(error(
                "page large range tables with --start and --limit (1 to 65536)",
                span,
            ));
        }
        let values = chunks
            .take(limit.unwrap_or(65536))
            .map(|(start, rows, total)| {
                Value::record(
                    record! {
                        "start" => Value::int(start as i64, span),
                        "rows" => Value::int(rows as i64, span),
                        "total" => Value::int(total as i64, span),
                    },
                    span,
                )
            });
        Ok(Value::list(values.collect(), span))
    }
}

pub(super) struct NpyProgress;
impl SimplePluginCommand for NpyProgress {
    type Plugin = MatrixPlugin;
    fn name(&self) -> &str {
        "vulkan matrix npy-progress"
    }
    fn description(&self) -> &str {
        "Return the number of committed rows in a pending NumPy output, or zero if none."
    }
    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .input_output_type(Type::Nothing, Type::Int)
            .required("path", SyntaxShape::Filepath, "NumPy .npy output file.")
    }
    fn run(
        &self,
        _plugin: &MatrixPlugin,
        engine: &EngineInterface,
        call: &EvaluatedCall,
        _input: &Value,
    ) -> Result<Value, LabeledError> {
        let rows = crate::file_io::progress(&path(engine, call)?)
            .map_err(|e| error(e.to_string(), call.head))?;
        Ok(Value::int(rows as i64, call.head))
    }
}

pub(super) struct FromNpy;
impl SimplePluginCommand for FromNpy {
    type Plugin = MatrixPlugin;
    fn name(&self) -> &str {
        "vulkan matrix from-npy"
    }
    fn description(&self) -> &str {
        "Import a C-order f32/f64 NumPy file without a userspace payload copy."
    }
    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .input_output_type(Type::Nothing, Type::Custom("vulkan matrix".into()))
            .required("path", SyntaxShape::Filepath, "NumPy .npy input file.")
            .named("device", SyntaxShape::String, "Explicit GPU selector (dN or iN).", None)
            .named("start", SyntaxShape::Int, "First row, starting at zero. Requires --rows.", None)
            .named("rows", SyntaxShape::Int, "Number of rows to read. Requires --start.", None)
            .switch("prefetch", "Ask Linux to read ahead one more range.", None)
            .switch("shared", "Keep a read-only file mapping as the GPU tensor; requires an aligned header. Keep the file unchanged while in use.", None)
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
        let range = region(call, "rows")?;
        let prefetch = call.has_flag("prefetch")?;
        if prefetch && range.is_none() {
            return Err(error("--prefetch requires --start and --rows", call.head));
        }
        let tensor = crate::file_io::load_region(
            &gpu,
            &path(engine, call)?,
            call.has_flag("shared")?,
            range.map(|(start, rows)| (start, rows, prefetch)),
        )
        .map_err(|e| error(e.to_string(), call.head))?;
        let dtype = if tensor.dtype == <f64 as cubecl::CubeElement>::cube_type() {
            "f64"
        } else {
            "f32"
        };
        plugin.register(engine, gpu, tensor, &device, dtype, call.head)
    }
}

pub(super) struct ToNpy;
impl SimplePluginCommand for ToNpy {
    type Plugin = MatrixPlugin;
    fn name(&self) -> &str {
        "vulkan matrix to-npy"
    }
    fn description(&self) -> &str {
        "Write GPU matrix data directly into NumPy file pages and sync the file."
    }
    fn signature(&self) -> Signature {
        Signature::build(SimplePluginCommand::name(self))
            .input_output_type(Type::Custom("vulkan matrix".into()), Type::Nothing)
            .required("path", SyntaxShape::Filepath, "NumPy .npy output file.")
            .named(
                "start",
                SyntaxShape::Int,
                "Next row to write. Requires --total.",
                None,
            )
            .named(
                "total",
                SyntaxShape::Int,
                "Publish after this many rows. Requires --start.",
                None,
            )
            .switch("force", "Atomically replace an existing output file.", None)
    }
    fn run(
        &self,
        plugin: &MatrixPlugin,
        engine: &EngineInterface,
        call: &EvaluatedCall,
        input: &Value,
    ) -> Result<Value, LabeledError> {
        let resident = plugin.held(input, call.head)?;
        crate::file_io::save_region(
            &resident.gpu,
            &resident.tensor,
            &path(engine, call)?,
            call.has_flag("force")?,
            region(call, "total")?,
        )
        .map_err(|e| error(e.to_string(), call.head))?;
        Ok(Value::nothing(call.head))
    }
}
