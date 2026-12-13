//! Shape changes share storage. Indexed copies stay on the GPU.
use crate::gpu::Result;
use cubecl::std::tensor::TensorHandle;

mod index;
pub(crate) use index::{concat, gather, slice};

pub(crate) fn permute(input: &TensorHandle, axes: &[usize]) -> Result<TensorHandle> {
    let rank = input.shape().len();
    if axes.len() != rank || !(0..rank).all(|axis| axes.contains(&axis)) {
        return Err("axes must contain each input axis exactly once".into());
    }
    let mut output = input.clone();
    for (position, &axis) in axes.iter().enumerate() {
        output.metadata.shape[position] = input.shape()[axis];
        output.metadata.strides[position] = input.strides()[axis];
    }
    Ok(output)
}

/// Reverses all axes, sharing the input buffer.
///
/// ```
/// # use cubecl::wgpu::WgpuDeviceKind;
/// # use nu_plugin_vulkan_matrix::{gpu, layout};
/// # let gpu = gpu::open_device(WgpuDeviceKind::DiscreteGpu(0))?;
/// # let a = ndarray::array![[1.0_f64, 2.0]];
/// let tensor = gpu::upload(&gpu, a.view())?;
/// assert_eq!(layout::transpose(&tensor).shape().as_slice(), &[2, 1]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn transpose(input: &TensorHandle) -> TensorHandle {
    let mut output = input.clone();
    output.metadata.shape.reverse();
    output.metadata.strides.reverse();
    output
}

/// Reshapes row-major contiguous storage without copying, like native Nu matrix reshape.
/// Nonstandard layouts and mismatched element counts are errors.
///
/// ```
/// # use cubecl::wgpu::WgpuDeviceKind;
/// # use nu_plugin_vulkan_matrix::{gpu, layout};
/// # let gpu = gpu::open_device(WgpuDeviceKind::DiscreteGpu(0))?;
/// # let a = ndarray::array![[1.0_f64, 2.0]];
/// let tensor = gpu::upload(&gpu, a.view())?;
/// assert_eq!(layout::reshape(&tensor, &[2])?.shape().as_slice(), &[2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn reshape(input: &TensorHandle, shape: &[usize]) -> Result<TensorHandle> {
    if input.shape().len() != input.strides().len() {
        return Err("shape and stride ranks differ".into());
    }
    let size = count_elements(shape)?;
    if size != count_elements(input.shape())? {
        return Err("cannot reshape: element counts differ".into());
    }
    let mut stride = 1;
    if size != 0 {
        for (&n, &s) in input.shape().iter().zip(input.strides().iter()).rev() {
            if n > 1 && s != stride {
                return Err("cannot reshape a nonstandard layout".into());
            }
            stride *= n;
        }
    }
    Ok(TensorHandle::new_contiguous(
        shape.to_vec(),
        input.handle.clone(),
        input.dtype,
    ))
}

pub(crate) fn output_bytes(gpu: &crate::gpu::Gpu, n: usize, width: usize) -> Result<usize> {
    let bytes = n.checked_mul(width).ok_or("output size overflow")?;
    if bytes as u64 > gpu.client.properties().memory.max_page_size {
        return Err("output exceeds the device allocation limit".into());
    }
    Ok(bytes)
}

pub(crate) fn count_elements(shape: &[usize]) -> Result<usize> {
    let size = shape
        .iter()
        .filter(|&&n| n != 0)
        .try_fold(1usize, |size, &n| {
            size.checked_mul(n).ok_or("shape size overflow")
        })?;
    if size > isize::MAX as usize {
        return Err("shape size overflow".into());
    }
    Ok(if shape.contains(&0) { 0 } else { size })
}
