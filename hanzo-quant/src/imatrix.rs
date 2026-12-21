use std::{
    collections::HashMap,
    fs,
    io::Cursor,
    path::Path,
    sync::{Arc, RwLock},
};

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use hanzo_ml::{Context, DType, Device, Result, Tensor, D};
use serde::{Deserialize, Serialize};

#[derive(Debug)]
struct ImatrixLayerStats_ {
    row_counts: usize,
    ncalls: usize,
    row_accum: Tensor,
}

#[derive(Debug, Clone)]
pub struct ImatrixLayerStats(Arc<RwLock<Option<ImatrixLayerStats_>>>);

impl ImatrixLayerStats {
    pub fn new(w: &Tensor, device: &Device) -> Result<Self> {
        Ok(Self(Arc::new(RwLock::new(Some(ImatrixLayerStats_ {
            row_counts: 0,
            ncalls: 0,
            row_accum: Tensor::zeros((w.dim(1)?,), DType::F32, device)?,
        })))))
    }

    pub fn process(&self, inp: &Tensor) -> Result<()> {
        let mut handle = self.0.write().unwrap();
        let this = handle.as_mut().context("Layer stats were dinitialized!")?;

        let inp = inp.reshape(((), inp.dim(D::Minus1)?))?;
        this.ncalls += 1;
        this.row_counts += inp.dim(D::Minus1)?;
        this.row_accum = (&this.row_accum + inp.to_dtype(DType::F32)?.sqr()?.sum(0)?)?;
        Ok(())
    }

    pub fn compute_imatrix(&self) -> Result<Tensor> {
        let handle = self.0.read().unwrap();
        let this = handle.as_ref().context("Layer stats were dinitialized!")?;
        (&this.row_accum / this.row_counts as f64)? * this.ncalls as f64
    }

    pub fn clear(&self) -> Result<()> {
        let mut handle = self.0.write().unwrap();
        *handle = None;
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub struct CollectedImatrixData(pub HashMap<usize, Option<Vec<f32>>>);

impl CollectedImatrixData {
    pub fn save_imatrix<P: AsRef<Path>>(&self, fname: P) -> Result<()> {
        if let Some(ext) = fname.as_ref().extension() {
            if ext != "cimatrix" {
                hanzo_ml::bail!(
                    "Expected a .cimatrix file to save collectd imatrix data to, got {:?}",
                    ext
                );
            }
        }
        let mut buf: Vec<u8> = Vec::new();
        let mut cursor = Cursor::new(&mut buf);

        // Number of entries
        cursor.write_u64::<LittleEndian>(self.0.len() as u64)?;

        for (i, data) in &self.0 {
            // i
            cursor.write_u64::<LittleEndian>(*i as u64)?;
            // has data
            cursor.write_u8(data.is_some() as u8)?;
            if let Some(data) = data {
                // data len
                cursor.write_u64::<LittleEndian>(data.len() as u64)?;
                // data
                for x in data {
                    cursor.write_f32::<LittleEndian>(*x)?;
                }
            }
        }

        fs::write(fname, buf)?;
        Ok(())
    }

    pub fn load_imatrix<P: AsRef<Path>>(fname: P) -> Result<Self> {
        let buf = crate::pinned::read(fname.as_ref())?;
        let mut cursor = Cursor::new(buf);

        let mut entries = HashMap::new();
        let num_entries = cursor.read_u64::<LittleEndian>()?;

        for _ in 0..num_entries {
            let i = cursor.read_u64::<LittleEndian>()?;
            let has_data = cursor.read_u8()? != 0;
            if has_data {
                let len_data = cursor.read_u64::<LittleEndian>()?;
                let mut data = Vec::new();
                for _ in 0..len_data {
                    data.push(cursor.read_f32::<LittleEndian>()?);
                }
                entries.insert(i as usize, Some(data));
            } else {
                entries.insert(i as usize, None);
            }
        }

        Ok(Self(entries))
    }
}

/// Load a GGUF-format `.imatrix` through the pinned file, so what is read is what was measured:
/// per entry a name, a call count and the values, each divided by the calls when there were any.
pub fn load_gguf_imatrix(fname: &Path) -> Result<HashMap<String, Vec<f32>>> {
    let buf = crate::pinned::read(fname)?;
    let mut cursor = Cursor::new(buf.as_slice());
    let short =
        |what: &str| hanzo_ml::Error::msg(format!("{}: truncated at {what}", fname.display()));
    let int = |what: &str, cursor: &mut Cursor<&[u8]>| -> Result<usize> {
        let n = cursor.read_i32::<LittleEndian>().map_err(|_| short(what))?;
        usize::try_from(n)
            .map_err(|_| hanzo_ml::Error::msg(format!("{}: negative {what}", fname.display())))
    };
    let left = |cursor: &Cursor<&[u8]>| buf.len() - cursor.position() as usize;

    let entries = int("number of entries", &mut cursor)?;
    if entries < 1 {
        hanzo_ml::bail!("No data in file {}", fname.display());
    }
    let mut all = HashMap::new();
    for _ in 0..entries {
        let len = int("name length", &mut cursor)?;
        if len > left(&cursor) {
            return Err(short("a name"));
        }
        let mut name = vec![0u8; len];
        std::io::Read::read_exact(&mut cursor, &mut name).map_err(|_| short("a name"))?;
        let name = String::from_utf8(name)
            .map_err(|e| hanzo_ml::Error::msg(format!("{}: invalid name: {e}", fname.display())))?;
        let ncall = int("call count", &mut cursor)?;
        let nval = int("value count", &mut cursor)?;
        if nval < 1 || nval > left(&cursor) / 4 {
            hanzo_ml::bail!("{}: invalid value count {nval} for {name}", fname.display());
        }
        let mut data = Vec::with_capacity(nval);
        for _ in 0..nval {
            let v = cursor
                .read_f32::<LittleEndian>()
                .map_err(|_| short("a value"))?;
            data.push(if ncall == 0 { v } else { v / ncall as f32 });
        }
        all.insert(name, data);
    }
    Ok(all)
}

#[cfg(test)]
mod gguf_tests {
    use super::*;
    use crate::pinned::{Dir, Load, Pinned};
    use std::path::PathBuf;

    fn entry(name: &[u8], calls: i32, values: &[f32]) -> Vec<u8> {
        let mut b = (name.len() as i32).to_le_bytes().to_vec();
        b.extend(name);
        b.extend(calls.to_le_bytes());
        b.extend((values.len() as i32).to_le_bytes());
        for v in values {
            b.extend(v.to_le_bytes());
        }
        b
    }

    fn file(declared: i32, entries: &[Vec<u8>]) -> Vec<u8> {
        let mut b = declared.to_le_bytes().to_vec();
        for e in entries {
            b.extend(e);
        }
        b
    }

    fn at(tag: &str, bytes: &[u8]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("imatrix-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("data.imatrix");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn why(tag: &str, bytes: &[u8]) -> String {
        load_gguf_imatrix(&at(tag, bytes))
            .expect_err("a file that is not an imatrix was read")
            .to_string()
    }

    #[test]
    fn values_are_divided_by_the_calls_that_made_them() {
        let bytes = file(
            2,
            &[
                entry(b"blk.0.attn", 2, &[2.0, 4.0]),
                entry(b"blk.1.attn", 0, &[3.0]),
            ],
        );
        let all = load_gguf_imatrix(&at("divide", &bytes)).unwrap();
        assert_eq!(all["blk.0.attn"], [1.0, 2.0]);
        assert_eq!(
            all["blk.1.attn"],
            [3.0],
            "no calls: the values stand as they are"
        );
    }

    #[test]
    fn a_count_the_file_cannot_hold_is_refused_before_anything_is_read_for_it() {
        assert!(why("none", &file(0, &[])).contains("No data"));
        assert!(why("negative-entries", &file(-1, &[])).contains("negative number of entries"));
        assert!(why("empty", &[]).contains("truncated at number of entries"));

        let mut b = file(1, &[]);
        b.extend((-4i32).to_le_bytes());
        assert!(why("negative-name", &b).contains("negative name length"));

        let mut b = file(1, &[]);
        b.extend(i32::MAX.to_le_bytes());
        b.extend(b"abc");
        assert!(why("long-name", &b).contains("truncated at a name"));

        let negative_calls = file(1, &[entry(b"w", -1, &[1.0])]);
        assert!(why("negative-calls", &negative_calls).contains("negative call count"));

        for (tag, declared) in [
            ("zero-values", 0),
            ("many-values", i32::MAX),
            ("few-values", 3),
        ] {
            let mut b = file(1, &[]);
            b.extend(1i32.to_le_bytes());
            b.extend(b"w");
            b.extend(1i32.to_le_bytes());
            b.extend(declared.to_le_bytes());
            b.extend(1.0f32.to_le_bytes());
            assert!(
                why(tag, &b).contains("invalid value count"),
                "{declared} values in a file that holds one"
            );
        }

        let more_entries_than_data = file(3, &[entry(b"w", 1, &[1.0])]);
        assert!(why("short", &more_entries_than_data).contains("truncated"));

        let not_text = file(1, &[entry(&[0xff, 0xfe], 1, &[1.0])]);
        assert!(why("not-text", &not_text).contains("invalid name"));
    }

    #[cfg(unix)]
    #[test]
    fn the_file_that_was_measured_is_the_file_read() {
        let root = at("pinned", b"").parent().unwrap().to_path_buf();
        let (a, b) = (root.join("a"), root.join("b"));
        for (dir, value) in [(&a, 1.0f32), (&b, 9.0)] {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(
                dir.join("data.imatrix"),
                file(1, &[entry(b"blk.0.attn", 1, &[value])]),
            )
            .unwrap();
        }
        let link = root.join("link");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&a, &link).unwrap();
        let path = link.join("data.imatrix");
        let load = Load::new();
        let _pin = Pinned::open(load, &Dir::of(&path).unwrap(), &path).unwrap();

        // The link is pointed at another directory after the file was measured.
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&b, &link).unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            file(1, &[entry(b"blk.0.attn", 1, &[9.0])]),
            "the path now names the other file"
        );

        let _in = load.enter();
        assert_eq!(load_gguf_imatrix(&path).unwrap()["blk.0.attn"], [1.0]);
    }
}
