use super::count_elements;
use crate::gpu::{Gpu, Result};
use cubecl::{bytes::Bytes, prelude::*, std::tensor::TensorHandle};

fn axis_len(input: &TensorHandle, axis: usize) -> Result<usize> {
    Ok(*input.shape().get(axis).ok_or("axis out of bounds")?)
}

pub(crate) fn slice(
    gpu: &Gpu,
    input: &TensorHandle,
    axis: usize,
    start: usize,
    end: usize,
) -> Result<TensorHandle> {
    if start > end || end > axis_len(input, axis)? {
        return Err("slice requires 0 <= start <= end <= axis length".into());
    }
    dispatch(gpu, input, axis, start, end - start, None, None)
}

pub(crate) fn gather(
    gpu: &Gpu,
    input: &TensorHandle,
    axis: usize,
    indices: Vec<u32>,
) -> Result<TensorHandle> {
    let len = axis_len(input, axis)?;
    if indices.iter().any(|&i| i as usize >= len) {
        return Err("gather index out of bounds".into());
    }
    dispatch(gpu, input, axis, 0, indices.len(), None, Some(indices))
}

pub(crate) fn concat(
    gpu: &Gpu,
    input: &TensorHandle,
    axis: usize,
    rhs: &TensorHandle,
) -> Result<TensorHandle> {
    if rhs.handle.service != gpu.client.service_id() {
        return Err("matrix belongs to another device".into());
    }
    if rhs.dtype != input.dtype {
        return Err("concat requires matching dtypes".into());
    }
    let len = axis_len(input, axis)?;
    if input.shape().len() != rhs.shape().len()
        || (0..input.shape().len()).any(|i| i != axis && input.shape()[i] != rhs.shape()[i])
    {
        return Err("concat dimensions must match outside the specified axis".into());
    }
    let other = rhs.shape()[axis];
    // Avoid binding an empty operand to a nonempty dispatch.
    let total = len.checked_add(other).ok_or("concat length overflow")?;
    if len == 0 || other == 0 {
        let source = if len == 0 { rhs } else { input };
        return slice(gpu, source, axis, 0, total);
    }
    dispatch(gpu, input, axis, 0, total, Some(rhs), None)
}

fn dispatch(
    gpu: &Gpu,
    input: &TensorHandle,
    axis: usize,
    start: usize,
    len: usize,
    rhs: Option<&TensorHandle>,
    indices: Option<Vec<u32>>,
) -> Result<TensorHandle> {
    let mut shape = input.shape().to_vec();
    shape[axis] = len;
    let size = count_elements(&shape)?;
    let bytes = super::output_bytes(gpu, size, input.dtype.size())?;
    let output = TensorHandle::new_contiguous(shape, gpu.client.empty(bytes), input.dtype);
    if size == 0 {
        return Ok(output);
    }
    let indices = indices.map(|ids| {
        let handle = gpu.client.create(Bytes::from_elems(ids));
        TensorHandle::new_contiguous(vec![len], handle, u32::cube_type()).into_arg()
    });
    let dim = CubeDim::new(&gpu.client, size);
    let count = cubecl::calculate_cube_count_elemwise(&gpu.client, size, dim);
    let address = input
        .required_address_type()
        .max(output.required_address_type());
    // Resident inputs have valid strides. Each caller checks the selected
    // coordinates against its source and preserves every other axis.
    unsafe {
        copy_axis::launch_unchecked(
            &gpu.client,
            count,
            dim,
            address,
            input.clone().into_arg(),
            rhs.cloned().map(TensorHandle::into_arg).into(),
            indices.into(),
            output.clone().into_arg(),
            axis,
            start,
            input.dtype,
        );
    }
    Ok(output)
}

#[cube]
fn read_axis<F: Float>(input: &Tensor<F>, output: &mut Tensor<F>, axis: usize, index: usize) -> F {
    let mut offset = index * input.stride(axis);
    for i in 0..output.rank() {
        if i != axis {
            let coord = ABSOLUTE_POS / output.stride(i) % output.shape(i);
            offset += coord * input.stride(i);
        }
    }
    input[offset]
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn copy_axis<F: Float>(
    input: &Tensor<F>,
    rhs: ComptimeOption<OwnedTensor<F>>,
    indices: ComptimeOption<OwnedTensor<u32>>,
    output: &mut Tensor<F>,
    axis: usize,
    start: usize,
    #[define(F)] _dtype: ElemType,
) {
    let pos = ABSOLUTE_POS;
    if pos < output.len() {
        let coord = pos / output.stride(axis) % output.shape(axis);
        #[comptime]
        let index = match indices {
            ComptimeOption::Some(ids) => ids[coord] as usize,
            ComptimeOption::None => coord + start,
        };
        #[comptime]
        let value = match rhs {
            ComptimeOption::Some(other) => {
                if index >= input.shape(axis) {
                    read_axis::<F>(&other, output, axis, index - input.shape(axis))
                } else {
                    read_axis::<F>(input, output, axis, index)
                }
            }
            ComptimeOption::None => read_axis::<F>(input, output, axis, index),
        };
        output[pos] = value;
    }
}
