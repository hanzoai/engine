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
    index: HashMap<String, usize>,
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
            for name in SafeTensors::deserialize(&map)?.names() {
                index.insert(name.to_string(), maps.len());
            }
            maps.push(map);
        }
        if index.is_empty() {
            bail!("no safetensors in {}", dir.display());
        }
        Ok(Self { maps, index })
    }

    /// Tensor `name` as float32, with its shape.
    pub fn float(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let file = *self
            .index
            .get(name)
            .with_context(|| format!("checkpoint has no {name}"))?;
        let tensors = SafeTensors::deserialize(&self.maps[file])?;
        let t = tensors.tensor(name)?;
        let data = t.data();
        let values = match t.dtype() {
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
        Ok((t.shape().to_vec(), values))
    }

    /// Row `row` of a matrix, without reading the rest of it.
    pub fn row(&self, name: &str, row: usize) -> Result<Vec<f32>> {
        let file = *self
            .index
            .get(name)
            .with_context(|| format!("checkpoint has no {name}"))?;
        let tensors = SafeTensors::deserialize(&self.maps[file])?;
        let t = tensors.tensor(name)?;
        let [rows, width] = t.shape() else {
            bail!("{name} is not a matrix");
        };
        if row >= *rows {
            bail!("row {row} of {name}, which has {rows}");
        }
        let bytes = match t.dtype() {
            Dtype::BF16 | Dtype::F16 => 2,
            other => bail!("{name} is {other:?}"),
        };
        let data = &t.data()[row * width * bytes..(row + 1) * width * bytes];
        Ok(data
            .chunks_exact(2)
            .map(|b| match t.dtype() {
                Dtype::BF16 => bf16::from_le_bytes([b[0], b[1]]).to_f32(),
                _ => f16::from_le_bytes([b[0], b[1]]).to_f32(),
            })
            .collect())
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
}
