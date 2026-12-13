mod format;
mod import;
mod regions;
mod transfer;
#[cfg(target_os = "linux")]
mod userptr;

use crate::gpu::{Gpu, Result};
use cubecl::std::tensor::TensorHandle;
pub(crate) use format::Layout;
pub(crate) use regions::progress;
use std::{fs::File, path::Path};
use vulkan_matrix_backend::{AutoCompiler, WgpuMemory, WgpuServer, wgpu};

pub(crate) fn chunks(
    path: &Path,
    rows: usize,
    start: usize,
) -> Result<impl ExactSizeIterator<Item = (usize, usize, usize)> + use<>> {
    let total = format::read(&mut File::open(path)?)?.shape[0];
    if rows == 0 || start > total {
        return Err("expected positive rows and start within the array".into());
    }
    Ok((start..total)
        .step_by(rows)
        .map(move |i| (i, rows.min(total - i), total)))
}

pub(crate) fn load_region(
    gpu: &Gpu,
    path: &Path,
    shared: bool,
    region: Option<(usize, usize, bool)>,
) -> Result<TensorHandle> {
    let mut file = File::open(path)?;
    let mut layout = format::read(&mut file)?;
    if let Some((start, rows, prefetch)) = region {
        let end = layout.offset + layout.bytes;
        layout = layout.rows(start, rows)?;
        let next = layout.offset + layout.bytes;
        if prefetch && next < end {
            use std::os::fd::AsRawFd;
            let length = layout.bytes.min(end - next);
            let status = unsafe {
                libc::posix_fadvise(
                    file.as_raw_fd(),
                    next.try_into()?,
                    length.try_into()?,
                    libc::POSIX_FADV_WILLNEED,
                )
            };
            if status != 0 {
                return Err(std::io::Error::from_raw_os_error(status).into());
            }
        }
    }
    load_layout(gpu, file, layout, shared)
}

pub(crate) fn load_layout(
    gpu: &Gpu,
    file: File,
    layout: Layout,
    shared: bool,
) -> Result<TensorHandle> {
    crate::gpu::check_dtype(gpu, layout.dtype)?;
    let end = layout.offset + layout.bytes;
    if layout.bytes == 0
        || crate::layout::count_elements(&layout.shape)?.checked_mul(layout.dtype.size())
            != Some(layout.bytes)
        || layout.bytes as u64 > gpu.client.properties().memory.max_page_size
    {
        return Err("invalid tensor size or device allocation limit exceeded".into());
    }
    gpu.client
        .exclusive(|| {
            (|| -> Result<TensorHandle> {
                let ctx = import::Context::new(gpu)?;
                let base = ctx.mapping_base(layout.offset)?;
                let offset = (layout.offset - base) as u64;
                let handle = if shared {
                    gpu.client
                        .memory_dedicated_allocation((), |()| gpu.client.empty(layout.bytes))
                } else {
                    gpu.client.empty(layout.bytes)
                };
                let resource = gpu
                    .client
                    .get_resource::<WgpuServer<AutoCompiler>>(handle.clone())?;
                let resource = resource.resource();
                let end = end as u64;
                if shared {
                    let size = resource.buffer.size();
                    let imported = import::Imported::region(
                        &ctx,
                        file,
                        size,
                        offset,
                        false,
                        end,
                        base as u64,
                    )?;
                    let address = imported.address;
                    let raw = unsafe {
                        wgpu::hal::vulkan::Buffer::from_raw_externally_owned(
                            imported.buffer,
                            Box::new(move || drop(imported)),
                        )
                    };
                    let buffer = unsafe {
                        gpu.device.create_buffer_from_hal::<wgpu::hal::api::Vulkan>(
                            raw,
                            &wgpu::BufferDescriptor {
                                label: Some("read-only NPY mapping"),
                                size,
                                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                                mapped_at_creation: false,
                            },
                        )
                    };
                    let binding = handle.clone().binding();
                    vulkan_matrix_backend::run_with_server::<WgpuServer<AutoCompiler>, _>(
                        &gpu.client,
                        move |server| unsafe {
                            server.replace_external(binding, WgpuMemory::new(buffer, address))
                        },
                    )??;
                } else {
                    let imported = import::Imported::region(
                        &ctx,
                        file,
                        end - base as u64,
                        0,
                        false,
                        end,
                        base as u64,
                    )?;
                    cubecl::future::block_on(gpu.client.sync_buffers([&handle]))?;
                    let raw = unsafe { resource.buffer.as_hal::<wgpu::hal::api::Vulkan>() }
                        .ok_or("Vulkan buffer required")?;
                    transfer::copy(
                        &ctx,
                        imported.buffer,
                        offset,
                        unsafe { raw.raw_handle() },
                        resource.offset,
                        layout.bytes as u64,
                    )?;
                }
                Ok(TensorHandle::new_contiguous(
                    layout.shape,
                    handle,
                    layout.dtype,
                ))
            })()
            .map_err(|e| e.to_string())
        })?
        .map_err(Into::into)
}

pub(crate) fn save_region(
    gpu: &Gpu,
    input: &TensorHandle,
    path: &Path,
    force: bool,
    region: Option<(usize, usize)>,
) -> Result<()> {
    crate::gpu::check_dtype(gpu, input.dtype)?;
    gpu.client
        .exclusive(|| {
            (|| -> Result<()> {
                use std::io::Write;
                let ctx = import::Context::new(gpu)?;
                let mut shape = input.shape().to_vec();
                if let Some((start, total)) = region {
                    let rows = *shape.first().ok_or("expected a row axis")?;
                    if rows == 0 || start >= total || rows > total - start {
                        return Err("output rows exceed the specified total".into());
                    }
                    shape[0] = total;
                }
                let header = format::header(&shape, input.dtype, ctx.alignment)?;
                let tensor = if crate::layout::reshape(input, input.shape()).is_ok() {
                    input.clone()
                } else {
                    cubecl::std::tensor::into_contiguous(
                        &gpu.client,
                        input.clone().binding(),
                        input.dtype,
                    )
                };
                let bytes = crate::layout::count_elements(tensor.shape())?
                    .checked_mul(tensor.dtype.size())
                    .ok_or("array size overflow")?;
                if let Some((start, total)) = region {
                    return regions::write(gpu, &ctx, &tensor, path, force, &header, start..total);
                }
                let end = header
                    .len()
                    .checked_add(bytes)
                    .ok_or("file size overflow")?;
                let parent = path.parent().ok_or("output path has no parent")?;
                let mut temp = tempfile::NamedTempFile::new_in(parent)?;
                temp.write_all(&header)?;
                temp.as_file().set_len(
                    end.checked_next_multiple_of(ctx.alignment)
                        .ok_or("file size overflow")? as u64,
                )?;
                write_tensor(gpu, &ctx, &tensor, temp.as_file(), 0, header.len(), bytes)?;
                temp.as_file().set_len(end as u64)?;
                temp.as_file().sync_all()?;
                if force {
                    temp.persist(path)?;
                } else {
                    temp.persist_noclobber(path)?;
                }
                File::open(parent)?.sync_all()?;
                Ok(())
            })()
            .map_err(|e| e.to_string())
        })?
        .map_err(Into::into)
}

fn write_tensor(
    gpu: &Gpu,
    ctx: &import::Context,
    tensor: &TensorHandle,
    file: &File,
    base: usize,
    offset: usize,
    bytes: usize,
) -> Result<()> {
    let end = offset + bytes;
    let imported = import::Imported::region(
        ctx,
        file.try_clone()?,
        (end - base) as u64,
        0,
        true,
        end as u64,
        base as u64,
    )?;
    cubecl::future::block_on(gpu.client.sync_buffers([&tensor.handle]))?;
    let resource = gpu
        .client
        .get_resource::<WgpuServer<AutoCompiler>>(tensor.handle.clone())?;
    let resource = resource.resource();
    let raw = unsafe { resource.buffer.as_hal::<wgpu::hal::api::Vulkan>() }
        .ok_or("Vulkan buffer required")?;
    transfer::copy(
        ctx,
        unsafe { raw.raw_handle() },
        resource.offset,
        imported.buffer,
        (offset - base) as u64,
        bytes as u64,
    )
}
