//! Convert the width-64 projections produced by stories.nu to GGUF v3 Q8_0.
use half::f16;
use std::{
    error::Error,
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::Path,
};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    let [_, dir, output] = args.as_slice() else {
        return Err("usage: quantize-stories STORIES260K-NPY-DIR OUTPUT.gguf".into());
    };
    let projections = [
        ("wq", 64u64),
        ("wk", 32),
        ("wv", 32),
        ("wo", 64),
        ("w1", 172),
        ("w3", 172),
    ];
    let tensors =
        (0..5).flat_map(|layer| projections.map(|(name, rows)| (format!("{layer}-{name}"), rows)));
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend((tensors.clone().count() as u64).to_le_bytes());
    header.extend(0u64.to_le_bytes());
    let bytes = |rows: u64| rows * 68;
    let padded = |rows| bytes(rows).next_multiple_of(32);
    let mut offset = 0u64;
    for (name, rows) in tensors.clone() {
        header.extend((name.len() as u64).to_le_bytes());
        header.extend(name.bytes());
        header.extend(2u32.to_le_bytes());
        header.extend(64u64.to_le_bytes());
        header.extend(rows.to_le_bytes());
        header.extend(8u32.to_le_bytes());
        header.extend(offset.to_le_bytes());
        offset += padded(rows);
    }
    header.resize(header.len().next_multiple_of(32), 0);
    let mut writer = BufWriter::new(File::create_new(output)?);
    writer.write_all(&header)?;
    for (name, rows) in tensors {
        let path = Path::new(dir).join(format!("{name}.npy"));
        let npy = npyz::NpyFile::new(BufReader::new(File::open(path)?))?;
        if npy.shape() != [rows, 64] || npy.order() != npyz::Order::C {
            return Err(format!("invalid projection {name}").into());
        }
        let mut data = npy.data::<f32>()?;
        for _ in 0..(rows * 2) {
            let mut block = [0.0f32; 32];
            let mut peak = 0.0f32;
            for x in &mut block {
                *x = data.next().ok_or("short projection")??;
                if !x.is_finite() {
                    return Err("expected finite weights".into());
                }
                peak = peak.max(x.abs());
            }
            let scale = peak / 127.0;
            let d = f16::from_f32(scale);
            if !d.is_finite() || (peak > 0.0 && d == f16::ZERO) {
                return Err("scale outside Q8_0 range".into());
            }
            let inv = if peak == 0.0 { 0.0 } else { scale.recip() };
            writer.write_all(&d.to_le_bytes())?;
            writer.write_all(&block.map(|x| (x * inv).round() as i8 as u8))?;
        }
        writer.write_all(&[0; 32][..(padded(rows) - bytes(rows)) as usize])?;
    }
    writer.flush()?;
    Ok(())
}
