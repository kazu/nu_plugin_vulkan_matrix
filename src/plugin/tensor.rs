use super::*;
use crate::layout;

pub(super) enum TensorCommand {
    Bmm,
    Exp,
    Sqrt,
    Rsqrt,
    Silu,
    Gelu,
    Softmax,
    Slice,
    Permute,
    Gather,
    Concat,
}

impl SimplePluginCommand for TensorCommand {
    type Plugin = MatrixPlugin;

    fn name(&self) -> &str {
        match self {
            Self::Bmm => "vulkan matrix bmm",
            Self::Exp => "vulkan matrix exp",
            Self::Sqrt => "vulkan matrix sqrt",
            Self::Rsqrt => "vulkan matrix rsqrt",
            Self::Silu => "vulkan matrix silu",
            Self::Gelu => "vulkan matrix gelu",
            Self::Softmax => "vulkan matrix softmax",
            Self::Slice => "vulkan matrix slice",
            Self::Permute => "vulkan matrix permute",
            Self::Gather => "vulkan matrix gather",
            Self::Concat => "vulkan matrix concat",
        }
    }

    fn description(&self) -> &str {
        match self {
            Self::Bmm => "Multiply the last two dimensions, broadcasting leading batch axes.",
            Self::Exp => "Compute the exponential of each element.",
            Self::Sqrt => "Compute the square root of each element.",
            Self::Rsqrt => "Compute the reciprocal square root of each element.",
            Self::Silu => "Apply the sigmoid linear unit elementwise.",
            Self::Gelu => "Apply the tanh approximation of GELU elementwise.",
            Self::Softmax => "Normalize exponentials along an axis after subtracting its maximum.",
            Self::Slice => "Copy a half-open interval along one axis into contiguous GPU storage.",
            Self::Permute => "Reorder axes while sharing GPU storage.",
            Self::Gather => "Copy selected indices in order, preserving duplicates.",
            Self::Concat => "Join two resident matrices along one axis.",
        }
    }

    fn signature(&self) -> Signature {
        let matrix = Type::Custom("vulkan matrix".into());
        let sig = Signature::build(SimplePluginCommand::name(self))
            .input_output_type(matrix.clone(), matrix);
        let list = SyntaxShape::List(Box::new(SyntaxShape::Int));
        let axis = |sig: Signature| sig.required("axis", SyntaxShape::Int, "Zero-based axis.");
        match self {
            Self::Bmm => sig.required("rhs", SyntaxShape::Any, "Right-hand matrix or batch."),
            Self::Softmax => sig.named(
                "axis",
                SyntaxShape::Int,
                "Zero-based axis (default: last).",
                Some('a'),
            ),
            Self::Exp | Self::Sqrt | Self::Rsqrt | Self::Silu | Self::Gelu => sig,
            Self::Slice => axis(sig)
                .required("start", SyntaxShape::Int, "First index, inclusive.")
                .required("end", SyntaxShape::Int, "Last boundary, exclusive."),
            Self::Permute => sig.required("axes", list, "All zero-based axes in output order."),
            Self::Gather => axis(sig).required("indices", list, "Zero-based indices to select."),
            Self::Concat => axis(sig).required("rhs", SyntaxShape::Any, "Matrix to append."),
        }
    }

    fn run(
        &self,
        plugin: &MatrixPlugin,
        engine: &EngineInterface,
        call: &EvaluatedCall,
        input: &Value,
    ) -> Result<Value, LabeledError> {
        let get = |value: &Value| plugin.held(value, call.head);
        let held = get(input)?;
        let gpu = &held.gpu;
        let input = &held.tensor;
        let unary = |op| crate::elementwise::apply(gpu, input, Operand::Scalar(0.), op, false);
        let tensor = match self {
            Self::Bmm => crate::matmul::bmm(gpu, input, &get(&call.req(0)?)?.tensor),
            Self::Exp => unary(Arithmetic::Exp),
            Self::Sqrt => unary(Arithmetic::Sqrt),
            Self::Rsqrt => unary(Arithmetic::Rsqrt),
            Self::Silu => unary(Arithmetic::Silu),
            Self::Gelu => unary(Arithmetic::Gelu),
            Self::Softmax => {
                let axis = call
                    .get_flag::<usize>("axis")?
                    .unwrap_or_else(|| input.shape().len().saturating_sub(1));
                crate::reduction::softmax(gpu, input, axis)
            }
            Self::Permute => layout::permute(input, &call.req::<Vec<usize>>(0)?),
            Self::Slice => layout::slice(gpu, input, call.req(0)?, call.req(1)?, call.req(2)?),
            Self::Gather => layout::gather(gpu, input, call.req(0)?, call.req(1)?),
            Self::Concat => layout::concat(gpu, input, call.req(0)?, &get(&call.req(1)?)?.tensor),
        }
        .map_err(|e| error(e.to_string(), call.head))?;
        let dtype = describe_dtype(&tensor);
        plugin.register(engine, gpu.clone(), tensor, &held.device, dtype, call.head)
    }
}
