//! Reading a checkpoint's safetensors files.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

pub struct Weights {
    maps: Vec<Mmap>,
    index: HashMap<String, Entry>,
}

/// Where a tensor's bytes are, read from the headers once.
struct Entry {
    file: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    at: usize,
    len: usize,
}

impl Weights {
    pub fn open(dir: &Path) -> Result<Self> {
        let mut maps = Vec::new();
        let mut index = HashMap::new();
        let mut files: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| Some(e.ok()?.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        for path in files {
            // Safety: checkpoint files are not written while they are being served.
            let map = unsafe { Mmap::map(&File::open(&path)?)? };
            for (name, t) in SafeTensors::deserialize(&map)?.tensors() {
                index.insert(
                    name,
                    Entry {
                        file: maps.len(),
                        dtype: t.dtype(),
                        shape: t.shape().to_vec(),
                        at: t.data().as_ptr() as usize - map.as_ptr() as usize,
                        len: t.data().len(),
                    },
                );
            }
            maps.push(map);
        }
        if index.is_empty() {
            bail!("no safetensors in {}", dir.display());
        }
        Ok(Self { maps, index })
    }

    fn entry(&self, name: &str) -> Result<(&Entry, &[u8])> {
        let e = self
            .index
            .get(name)
            .with_context(|| format!("checkpoint has no {name}"))?;
        Ok((e, &self.maps[e.file][e.at..e.at + e.len]))
    }

    /// Tensor `name` as float32, with its shape.
    pub fn float(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (e, data) = self.entry(name)?;
        let values = match e.dtype {
            Dtype::BF16 => data
                .chunks_exact(2)
                .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            Dtype::F16 => data
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            Dtype::F32 => data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            other => {
                bail!("{name} is {other:?}; the Neural Engine graph takes unquantized weights")
            }
        };
        Ok((e.shape.clone(), values))
    }

    /// Row `row` of a matrix, without reading the rest of it.
    pub fn row(&self, name: &str, row: usize) -> Result<Vec<f32>> {
        let (e, data) = self.entry(name)?;
        let [rows, width] = e.shape[..] else {
            bail!("{name} is not a matrix");
        };
        if row >= rows {
            bail!("row {row} of {name}, which has {rows}");
        }
        let bytes = match e.dtype {
            Dtype::BF16 | Dtype::F16 => 2,
            other => bail!("{name} is {other:?}"),
        };
        let data = &data[row * width * bytes..(row + 1) * width * bytes];
        Ok(data
            .chunks_exact(2)
            .map(|b| match e.dtype {
                Dtype::BF16 => bf16::from_le_bytes([b[0], b[1]]).to_f32(),
                _ => f16::from_le_bytes([b[0], b[1]]).to_f32(),
            })
            .collect())
    }

    /// Tensor `name` as stored: its shape and bytes.
    pub fn raw(&self, name: &str) -> Result<(&[usize], &[u8])> {
        let (e, data) = self.entry(name)?;
        Ok((&e.shape, data))
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
}
