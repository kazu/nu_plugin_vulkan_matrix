use super::Weight;
use crate::{gpu::Result, layout::count_elements};
use std::collections::HashSet;

struct Header<'a>(&'a [u8]);

impl<'a> Header<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        self.0
            .split_off(..n)
            .ok_or_else(|| "truncated GGUF header".into())
    }

    fn word(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn length(&mut self) -> Result<usize> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?).try_into()?)
    }

    fn text(&mut self) -> Result<&'a str> {
        let n = self.length()?;
        Ok(std::str::from_utf8(self.take(n)?)?)
    }

    // Skip typed metadata without collecting vocabulary or tokenizer arrays.
    fn skip(&mut self, kind: u32, n: usize, depth: usize) -> Result<()> {
        let width = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..n {
                    let bytes = self.length()?;
                    self.take(bytes)?;
                }
                return Ok(());
            }
            9 if depth < 32 => {
                for _ in 0..n {
                    let element = self.word()?;
                    let count = self.length()?;
                    self.skip(element, count, depth + 1)?;
                }
                return Ok(());
            }
            _ => return Err("unsupported GGUF metadata type or nesting".into()),
        };
        self.take(n.checked_mul(width).ok_or("GGUF metadata size overflow")?)?;
        Ok(())
    }
}

pub(super) fn read(data: &[u8], name: &str) -> Result<Weight> {
    let mut header = Header(data);
    if header.take(4)? != b"GGUF" || header.word()? != 3 {
        return Err("expected little-endian GGUF version 3".into());
    }
    let tensors = header.length()?;
    let metadata = header.length()?;
    let mut alignment = 32usize;
    let mut names = HashSet::new();
    for _ in 0..metadata {
        let key = header.text()?;
        if !names.insert(key) {
            return Err("duplicate GGUF metadata key".into());
        }
        let kind = header.word()?;
        if key == "general.alignment" {
            if kind != 4 {
                return Err("GGUF alignment must be uint32".into());
            }
            alignment = header.word()? as usize;
            if alignment == 0 || !alignment.is_multiple_of(8) {
                return Err("GGUF alignment must be a positive multiple of eight".into());
            }
        } else {
            header.skip(kind, 1, 0)?;
        }
    }
    names.clear();
    let mut selected = None;
    let mut ranges = Vec::new();
    for _ in 0..tensors {
        let key = header.text()?;
        if key.is_empty() || key.len() > 64 || !names.insert(key) {
            return Err("invalid or duplicate GGUF tensor name".into());
        }
        let rank = header.word()?;
        if !(1..=4).contains(&rank) {
            return Err("GGUF tensor rank must be between one and four".into());
        }
        // GGUF stores the fastest-changing dimension first.
        let mut shape = Vec::with_capacity(rank as usize);
        for _ in 0..rank {
            shape.push(header.length()?);
        }
        shape.reverse();
        let kind = header.word()?;
        let offset = header.length()?;
        let (block, bytes) = match kind {
            0 => (1, 4),
            1 | 30 => (1, 2),
            8 => (32, 34),
            28 => (1, 8),
            _ => return Err("unsupported GGUF tensor encoding".into()),
        };
        let elements = count_elements(&shape)?;
        if elements == 0
            || !shape[shape.len() - 1].is_multiple_of(block)
            || !offset.is_multiple_of(alignment)
        {
            return Err("invalid GGUF shape, block width or alignment".into());
        }
        let end = (elements / block)
            .checked_mul(bytes)
            .and_then(|size| offset.checked_add(size))
            .ok_or("GGUF tensor size overflow")?;
        ranges.push((offset, end));
        if key == name {
            selected = Some(Weight {
                shape,
                kind,
                range: offset..end,
            });
        }
    }
    let base = (data.len() - header.0.len())
        .checked_next_multiple_of(alignment)
        .ok_or("GGUF data offset overflow")?;
    ranges.sort_unstable();
    let mut previous = 0;
    for (start, end) in ranges {
        if start < previous || end > data.len().saturating_sub(base) {
            return Err("overlapping or truncated GGUF tensor".into());
        }
        previous = end;
    }
    let mut weight = selected.ok_or("tensor name not found")?;
    weight.range = base + weight.range.start..base + weight.range.end;
    Ok(weight)
}
