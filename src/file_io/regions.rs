use super::{Gpu, Result, TensorHandle, import, write_tensor};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    ops::Range,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
};

fn staging(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".partial");
    name.into()
}

pub(crate) fn progress(path: &Path) -> Result<usize> {
    Ok(pending(path, &staging(path))?.unwrap_or(0))
}

// Publication can precede removal of the staging link, cursor or directory.
// A cursor alone must never authorize another write to the published inode.
fn pending(path: &Path, dir: &Path) -> Result<Option<usize>> {
    if !dir.try_exists()? {
        return Ok(None);
    }
    if !dir.symlink_metadata()?.is_dir() {
        return Err("expected a staging directory".into());
    }
    let data = dir.join("data.npy");
    let meta = match data.symlink_metadata() {
        Ok(meta) if meta.is_file() => meta,
        Ok(_) => return Err("expected a regular staging file".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && path.is_file() => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if let Ok(dst) = path.metadata()
        && (dst.dev(), dst.ino()) == (meta.dev(), meta.ino())
    {
        if path.is_symlink() {
            return Err("output points into the staging directory".into());
        }
        return Ok(None);
    }
    if meta.nlink() != 1 {
        return Err("staging file has other hard links".into());
    }
    Ok(Some(fs::read_to_string(dir.join("rows"))?.parse()?))
}

pub(super) fn write(
    gpu: &Gpu,
    ctx: &import::Context,
    tensor: &TensorHandle,
    path: &Path,
    force: bool,
    header: &[u8],
    remaining: Range<usize>,
) -> Result<()> {
    let parent = path.parent().ok_or("output path has no parent")?;
    let dir = staging(path);
    let data = dir.join("data.npy");
    let rows = tensor.shape()[0];
    let width = crate::layout::count_elements(&tensor.shape()[1..])?
        .checked_mul(tensor.dtype.size())
        .ok_or("row size overflow")?;
    let end = remaining
        .end
        .checked_mul(width)
        .and_then(|bytes| header.len().checked_add(bytes))
        .ok_or("file size overflow")?;
    let offset = header.len() + remaining.start * width;
    let next = remaining.start + rows;
    if !force && path.try_exists()? {
        return Err("output already exists".into());
    }
    let cursor = pending(path, &dir)?;
    if remaining.start != cursor.unwrap_or(0) {
        return Err("start must equal the number of committed rows".into());
    }
    // The single writer can restart after a stop before the cursor rename.
    let replacement = dir.join("rows.next");
    if cursor.is_some() && replacement.try_exists()? {
        fs::remove_file(&replacement)?;
    }
    if cursor.is_none() {
        if dir.try_exists()? {
            // Only an explicit restart can discard published staging metadata.
            let rows = dir.join("rows");
            if rows.try_exists()? {
                fs::read_to_string(&rows)?.parse::<usize>()?;
            }
            for entry in [&data, &rows] {
                if entry.try_exists()? {
                    fs::remove_file(entry)?;
                }
            }
            fs::remove_dir(&dir)?;
        }
        // Publish both files together. Preallocate only the logical extent.
        let stage = tempfile::tempdir_in(parent)?;
        let mut file = File::create(stage.path().join("data.npy"))?;
        file.write_all(header)?;
        file.set_len(end as u64)?;
        file.sync_all()?;
        let mut cursor = File::create(stage.path().join("rows"))?;
        cursor.write_all(b"0")?;
        cursor.sync_all()?;
        File::open(stage.path())?.sync_all()?;
        fs::rename(stage.path(), &dir)?;
        File::open(parent)?.sync_all()?;
    }
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&data)?;
    let mut existing = vec![0; header.len()];
    file.read_exact(&mut existing)?;
    if existing != header || file.metadata()?.len() != end as u64 {
        return Err("partial output has a different shape, dtype or length".into());
    }
    let base = ctx.mapping_base(offset)?;
    write_tensor(gpu, ctx, tensor, &file, base, offset, rows * width)?;
    file.sync_all()?;
    // A failed final publish leaves the last interval available for retry.
    if next < remaining.end {
        let mut cursor = File::create_new(&replacement)?;
        write!(cursor, "{next}")?;
        cursor.sync_all()?;
        fs::rename(replacement, dir.join("rows"))?;
        File::open(&dir)?.sync_all()?;
    } else {
        if force {
            fs::rename(&data, path)?;
        } else {
            fs::hard_link(&data, path)?;
            fs::remove_file(&data)?;
        }
        File::open(parent)?.sync_all()?;
        fs::remove_file(dir.join("rows"))?;
        fs::remove_dir(dir)?;
        File::open(parent)?.sync_all()?;
    }
    Ok(())
}
