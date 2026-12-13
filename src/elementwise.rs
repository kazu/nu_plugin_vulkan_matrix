//! Typed element arithmetic uses fresh outputs; inputs remain immutable.
use crate::{
    gpu::{Gpu, Result, check_precision},
    layout::count_elements,
};
use cubecl::{prelude::*, std::tensor::TensorHandle};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Arithmetic {
    Add,
    Subtract,
    Multiply,
    Divide,
    Exp,
    Sqrt,
    Rsqrt,
    Silu,
    Gelu,
    ExpDifference,
    Normalize,
}

pub(crate) enum Operand<'a> {
    Tensor(&'a TensorHandle),
    Scalar(f64),
}

// GLSL.std.450 Exp is unavailable for doubles. In the representable range,
// |x / 2048| < 0.367 and the degree-14 Taylor remainder is below 4e-19.
#[cube]
fn exponential<F: Float>(x: F, #[comptime] double: bool) -> F {
    if double {
        if x < F::new(-746.0_f32) {
            F::new(0.0_f32)
        } else if x > F::new(710.0_f32) {
            F::cast_from(f32::reinterpret(0x7f80_0000u32))
        } else {
            let r = x / F::new(2048.0_f32);
            let mut p = F::new(1.0_f32);
            #[unroll]
            for i in 0..14 {
                p = F::new(1.0_f32) + r * p / (F::new(14.0_f32) - F::cast_from(i));
            }
            #[unroll]
            for _i in 0..11 {
                p = p * p;
            }
            p
        }
    } else {
        F::exp(x)
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn evaluate<F: Float>(
    a: &Tensor<F>,
    b: &Tensor<F>,
    out: &mut Tensor<F>,
    scalar: InputScalar,
    #[comptime] scalar_rhs: bool,
    #[comptime] op: u8,
    #[comptime] double: bool,
    #[define(F)] _dtype: ElemType,
) {
    let pos = ABSOLUTE_POS;
    if pos < out.len() {
        let mut ai = 0;
        let mut bi = 0;
        for axis in 0..out.rank() {
            let coordinate = pos / out.stride(axis) % out.shape(axis);
            ai += coordinate * a.stride(axis);
            if !scalar_rhs {
                bi += coordinate * b.stride(axis);
            }
        }
        let x = a[ai];
        let y = if scalar_rhs { scalar.get::<F>() } else { b[bi] };
        out[pos] = if op == 0 {
            x + y
        } else if op == 1 {
            x - y
        } else if op == 2 {
            x * y
        } else if comptime!(op == Arithmetic::Divide as u8) {
            x / y
        } else if comptime!(op == Arithmetic::Normalize as u8) {
            // A NaN denominator must propagate to every entry of the row.
            if y > F::new(0.0_f32) { x / y } else { y }
        } else if comptime!(op == Arithmetic::Exp as u8) {
            exponential::<F>(x, double)
        } else if comptime!(op == Arithmetic::ExpDifference as u8) {
            exponential::<F>(x - y, double)
        } else if comptime!(op == Arithmetic::Sqrt as u8 || op == Arithmetic::Rsqrt as u8) {
            // Some drivers produce infinity for negative double-precision inputs.
            if x >= F::new(0.0_f32) {
                let root = F::sqrt(x);
                if comptime!(op == Arithmetic::Rsqrt as u8) {
                    F::new(1.0_f32) / root
                } else {
                    root
                }
            } else {
                F::cast_from(f32::reinterpret(0x7fc0_0000u32))
            }
        } else {
            // tanh-GELU uses (1 + tanh(t)) / 2 = sigmoid(2t).
            let z = if comptime!(op == Arithmetic::Gelu as u8) {
                let a = F::cast_from(1.5957691216057308f64);
                let b = F::cast_from(0.044715f64);
                a * x * (F::new(1.0_f32) + b * x * x)
            } else {
                x
            };
            let e = exponential::<F>(-F::abs(z), double);
            let numerator = if x == F::cast_from(f32::reinterpret(0xff80_0000u32)) {
                F::new(-0.0_f32)
            } else if z < F::new(0.0_f32) {
                x * e
            } else {
                x
            };
            numerator / (F::new(1.0_f32) + e)
        };
    }
}

pub(crate) fn apply(
    gpu: &Gpu,
    a: &TensorHandle,
    rhs: Operand<'_>,
    op: Arithmetic,
    broadcast: bool,
) -> Result<TensorHandle> {
    let (mut b, scalar, scalar_rhs) = match rhs {
        Operand::Tensor(b) => {
            if a.dtype != b.dtype {
                return Err("element operations require matching dtypes".into());
            }
            if b.handle.service != gpu.client.service_id() {
                return Err("matrix belongs to another device".into());
            }
            if !broadcast && a.shape() != b.shape() {
                return Err("matrix shapes differ; use --broadcast for RHS broadcasting".into());
            }
            (b.clone(), 0., false)
        }
        Operand::Scalar(s) => (a.clone(), s, true),
    };
    if a.handle.service != gpu.client.service_id() {
        return Err("matrix belongs to another device".into());
    }
    if !scalar_rhs {
        if b.shape().len() > a.shape().len() {
            return Err("cannot broadcast RHS to the input shape".into());
        }
        while b.shape().len() < a.shape().len() {
            b.metadata.shape.insert(0, 1);
            b.metadata.strides.insert(0, 0);
        }
        for axis in 0..a.shape().len() {
            if b.shape()[axis] == 1 {
                b.metadata.strides[axis] = 0;
            } else if b.shape()[axis] != a.shape()[axis] {
                return Err("cannot broadcast RHS to the input shape".into());
            }
        }
    }
    let size = count_elements(a.shape())?;
    let out = TensorHandle::new_contiguous(
        a.shape().to_vec(),
        gpu.client.empty(
            size.checked_mul(a.dtype.size())
                .ok_or("byte size overflow")?,
        ),
        a.dtype,
    );
    if size != 0 {
        let dim = CubeDim::new(&gpu.client, size);
        let count = cubecl::calculate_cube_count_elemwise(&gpu.client, size, dim);
        // All tensors originate from validated uploads/layouts; each output coordinate
        // addresses matching input axes, with zero strides only for broadcast axes.
        unsafe {
            evaluate::launch_unchecked(
                &gpu.client,
                count,
                dim,
                out.required_address_type(),
                a.clone().into_arg(),
                b.into_arg(),
                out.clone().into_arg(),
                InputScalar::new(scalar, a.dtype),
                scalar_rhs,
                op as u8,
                a.dtype == f64::cube_type(),
                a.dtype,
            );
        }
    }
    Ok(out)
}

pub(crate) fn create<T: CubeElement>(
    gpu: &Gpu,
    shape: &[usize],
    identity: bool,
) -> Result<TensorHandle> {
    check_precision::<T>(gpu)?;
    if shape.is_empty() {
        return Err("at least one dimension is required".into());
    }
    count_elements(shape)?
        .checked_mul(T::cube_type().size())
        .ok_or("byte size overflow")?;
    if identity && (shape.len() != 2 || shape[0] != shape[1]) {
        return Err("identity requires a square shape".into());
    }
    let tensor = if shape.contains(&0) {
        TensorHandle::new_contiguous(shape.to_vec(), gpu.client.empty(0), T::cube_type())
    } else if identity {
        let tensor = TensorHandle::empty(&gpu.client, shape.to_vec(), T::cube_type());
        cubecl::std::tensor::identity::launch(&gpu.client, &tensor);
        tensor
    } else {
        TensorHandle::zeros(&gpu.client, shape.to_vec(), T::cube_type())
    };
    Ok(tensor)
}
