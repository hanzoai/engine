//! Builder for one MIL function and its weight file.
//! Blob layout: coremltools `MILBlob/Blob/StorageFormat.hpp`, version 2.

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::Result;
use half::f16;

use crate::proto::Msg;

/// Keeps a divisor from being zero: float16's smallest normal number.
const FLOOR: f32 = 6.103_515_6e-5;
const BOOL: i64 = 1;
const STRING: i64 = 2;
const FLOAT16: i64 = 10;
const INT32: i64 = 23;
/// `ArrayFeatureType.ArrayDataType`.
const ARRAY_FLOAT16: i64 = 65552;
const ARRAY_INT32: i64 = 131_104;

/// A value in the program: its name and shape.
#[derive(Clone)]
pub struct V {
    pub name: String,
    pub shape: Vec<usize>,
    dtype: i64,
}

fn tensor_type(dtype: i64, shape: &[usize]) -> Msg {
    let mut t = Msg::default().int(1, dtype).int(2, shape.len() as i64);
    for &d in shape {
        t = t.msg(3, Msg::default().msg(1, Msg::default().int(1, d as i64)));
    }
    Msg::default().msg(1, t)
}

fn broadcast(a: &[usize], b: &[usize]) -> Vec<usize> {
    let n = a.len().max(b.len());
    let at = |s: &[usize], i: usize| {
        if i + s.len() < n {
            1
        } else {
            s[i + s.len() - n]
        }
    };
    (0..n).map(|i| at(a, i).max(at(b, i))).collect()
}

/// The `name` attribute every operation carries.
fn label(name: &str) -> Msg {
    Msg::default().msg(2, tensor_type(STRING, &[])).msg(
        3,
        Msg::default().msg(1, Msg::default().msg(4, Msg::default().str(1, name))),
    )
}

enum Arg<'a> {
    One(&'a str, &'a str),
    Many(&'a str, &'a [V]),
}

pub struct Program {
    ops: Vec<Msg>,
    inputs: Vec<(String, Vec<usize>, i64)>,
    outputs: Vec<V>,
    blob: BufWriter<File>,
    blobs: u32,
    next: usize,
}

impl Program {
    /// Start a program whose weights are written into the package at `dir`.
    pub fn create(dir: &Path) -> Result<Self> {
        let weights = dir.join("Data/com.apple.CoreML/weights");
        std::fs::create_dir_all(&weights)?;
        let mut blob = BufWriter::with_capacity(1 << 22, File::create(weights.join("weight.bin"))?);
        blob.write_all(&[0; 64])?;
        Ok(Self {
            ops: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            blob,
            blobs: 0,
            next: 0,
        })
    }

    fn name(&mut self) -> String {
        self.next += 1;
        format!("o{}", self.next)
    }

    fn emit(&mut self, kind: &str, args: &[Arg], shape: &[usize], dtype: i64) -> V {
        let name = self.name();
        let mut op = Msg::default().str(1, kind);
        for arg in args {
            let (key, argument) = match arg {
                Arg::One(key, v) => (*key, Msg::default().msg(1, Msg::default().str(1, v))),
                Arg::Many(key, vs) => (
                    *key,
                    vs.iter().fold(Msg::default(), |a, v| {
                        a.msg(1, Msg::default().str(1, &v.name))
                    }),
                ),
            };
            op = op.entry(2, key, argument);
        }
        let out = Msg::default()
            .str(1, &name)
            .msg(2, tensor_type(dtype, shape));
        self.ops.push(op.msg(3, out).entry(5, "name", label(&name)));
        V {
            name,
            shape: shape.to_vec(),
            dtype,
        }
    }

    fn constant(&mut self, shape: &[usize], dtype: i64, payload: (u32, Msg)) -> V {
        let name = self.name();
        let value = Msg::default()
            .msg(2, tensor_type(dtype, shape))
            .msg(payload.0, payload.1);
        let out = Msg::default()
            .str(1, &name)
            .msg(2, tensor_type(dtype, shape));
        self.ops.push(
            Msg::default()
                .str(1, "const")
                .msg(3, out)
                .entry(5, "name", label(&name))
                .entry(5, "val", value),
        );
        V {
            name,
            shape: shape.to_vec(),
            dtype,
        }
    }

    fn immediate(&mut self, shape: &[usize], dtype: i64, field: u32, values: Msg) -> V {
        let tensor = Msg::default().msg(field, values);
        self.constant(shape, dtype, (3, Msg::default().msg(1, tensor)))
    }

    fn int_list(&mut self, v: &[i64]) -> V {
        self.immediate(&[v.len()], INT32, 2, Msg::default().ints(1, v))
    }

    fn int(&mut self, v: i64) -> V {
        self.immediate(&[], INT32, 2, Msg::default().ints(1, &[v]))
    }

    fn bools(&mut self, v: &[bool]) -> V {
        let v: Vec<i64> = v.iter().map(|&b| i64::from(b)).collect();
        self.immediate(&[v.len()], BOOL, 3, Msg::default().ints(1, &v))
    }

    fn boolean(&mut self, v: bool) -> V {
        self.immediate(&[], BOOL, 3, Msg::default().ints(1, &[i64::from(v)]))
    }

    fn string(&mut self, v: &str) -> V {
        self.immediate(&[], STRING, 4, Msg::default().str(1, v))
    }

    /// A float16 constant held in the weight file.
    pub fn weight(&mut self, shape: &[usize], data: &[f16]) -> Result<V> {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        let at = self.blob.stream_position()?;
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let offset = at + 64;
        let mut meta = [0u8; 64];
        meta[0..4].copy_from_slice(&0xDEAD_BEEF_u32.to_le_bytes());
        meta[4..8].copy_from_slice(&1u32.to_le_bytes()); // BlobDataType::Float16
        meta[8..16].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
        meta[16..24].copy_from_slice(&offset.to_le_bytes());
        self.blob.write_all(&meta)?;
        self.blob.write_all(&bytes)?;
        self.blob
            .write_all(&vec![0; bytes.len().next_multiple_of(64) - bytes.len()])?;
        self.blobs += 1;
        let value = Msg::default()
            .str(1, "@model_path/weights/weight.bin")
            .int(2, at as i64);
        Ok(self.constant(shape, FLOAT16, (5, value)))
    }

    /// A float16 scalar, held in the program itself.
    pub fn scalar(&mut self, v: f32) -> Result<V> {
        let bytes = Msg::default().bytes(1, &f16::from_f32(v).to_le_bytes());
        Ok(self.immediate(&[], FLOAT16, 7, bytes))
    }

    pub fn input(&mut self, name: &str, shape: &[usize]) -> V {
        self.inputs.push((name.into(), shape.to_vec(), FLOAT16));
        V {
            name: name.into(),
            shape: shape.to_vec(),
            dtype: FLOAT16,
        }
    }

    /// Make `x` the program's output `name`.
    pub fn output(&mut self, name: &str, x: &V) {
        let out = Msg::default()
            .str(1, name)
            .msg(2, tensor_type(x.dtype, &x.shape));
        self.ops.push(
            Msg::default()
                .str(1, "identity")
                .entry(
                    2,
                    "x",
                    Msg::default().msg(1, Msg::default().str(1, &x.name)),
                )
                .msg(3, out)
                .entry(5, "name", label(name)),
        );
        self.outputs.push(V {
            name: name.into(),
            shape: x.shape.clone(),
            dtype: x.dtype,
        });
    }

    fn unary(&mut self, kind: &str, x: &V) -> V {
        self.emit(kind, &[Arg::One("x", &x.name)], &x.shape, FLOAT16)
    }

    /// `x * sigmoid(x)`, written out: the Neural Engine's own `silu` returns about half the
    /// value for inputs near zero.
    pub fn silu(&mut self, x: &V) -> V {
        let gate = self.sigmoid(x);
        self.mul(x, &gate)
    }

    pub fn sigmoid(&mut self, x: &V) -> V {
        self.unary("sigmoid", x)
    }

    pub fn tanh(&mut self, x: &V) -> V {
        self.unary("tanh", x)
    }

    pub fn round(&mut self, x: &V) -> V {
        self.unary("round", x)
    }

    /// `x` held within `low..=high`.
    pub fn clip(&mut self, x: &V, low: f32, high: f32) -> Result<V> {
        let low = self.scalar(low)?;
        let high = self.scalar(high)?;
        Ok(self.emit(
            "clip",
            &[
                Arg::One("x", &x.name),
                Arg::One("alpha", &low.name),
                Arg::One("beta", &high.name),
            ],
            &x.shape,
            FLOAT16,
        ))
    }

    pub fn exp(&mut self, x: &V) -> V {
        self.unary("exp", x)
    }

    pub fn relu(&mut self, x: &V) -> V {
        self.unary("relu", x)
    }

    pub fn abs(&mut self, x: &V) -> V {
        self.unary("abs", x)
    }

    pub fn log(&mut self, x: &V) -> Result<V> {
        self.with_epsilon("log", x, 0.0)
    }

    /// `1 / sqrt(x + eps)`.
    pub fn rsqrt(&mut self, x: &V, eps: f32) -> Result<V> {
        self.with_epsilon("rsqrt", x, eps)
    }

    fn with_epsilon(&mut self, kind: &str, x: &V, eps: f32) -> Result<V> {
        let eps = self.scalar(eps)?;
        Ok(self.emit(
            kind,
            &[Arg::One("x", &x.name), Arg::One("epsilon", &eps.name)],
            &x.shape,
            FLOAT16,
        ))
    }

    fn binary(&mut self, kind: &str, x: &V, y: &V) -> V {
        let shape = broadcast(&x.shape, &y.shape);
        self.emit(
            kind,
            &[Arg::One("x", &x.name), Arg::One("y", &y.name)],
            &shape,
            FLOAT16,
        )
    }

    pub fn add(&mut self, x: &V, y: &V) -> V {
        self.binary("add", x, y)
    }

    pub fn sub(&mut self, x: &V, y: &V) -> V {
        self.binary("sub", x, y)
    }

    pub fn mul(&mut self, x: &V, y: &V) -> V {
        self.binary("mul", x, y)
    }

    pub fn div(&mut self, x: &V, y: &V) -> V {
        self.binary("real_div", x, y)
    }

    /// `x @ y`.
    pub fn matmul(&mut self, x: &V, y: &V) -> V {
        let r = x.shape.len();
        let mut shape = broadcast(&x.shape[..r - 2], &y.shape[..y.shape.len() - 2]);
        shape.push(x.shape[r - 2]);
        shape.push(y.shape[y.shape.len() - 1]);
        let no = self.boolean(false);
        self.emit(
            "matmul",
            &[
                Arg::One("x", &x.name),
                Arg::One("y", &y.name),
                Arg::One("transpose_x", &no.name),
                Arg::One("transpose_y", &no.name),
            ],
            &shape,
            FLOAT16,
        )
    }

    pub fn conv(&mut self, x: &V, weight: &V, groups: usize) -> V {
        let k = weight.shape[3];
        let shape = [1, weight.shape[0], 1, x.shape[3] + 1 - k];
        let ones = self.int_list(&[1, 1]);
        let pad = self.int_list(&[0, 0, 0, 0]);
        let kind = self.string("valid");
        let groups = self.int(groups as i64);
        self.emit(
            "conv",
            &[
                Arg::One("x", &x.name),
                Arg::One("weight", &weight.name),
                Arg::One("strides", &ones.name),
                Arg::One("dilations", &ones.name),
                Arg::One("pad", &pad.name),
                Arg::One("pad_type", &kind.name),
                Arg::One("groups", &groups.name),
            ],
            &shape,
            FLOAT16,
        )
    }

    pub fn reshape(&mut self, x: &V, shape: &[usize]) -> V {
        assert_eq!(
            x.shape.iter().product::<usize>(),
            shape.iter().product::<usize>()
        );
        let s = self.int_list(&shape.iter().map(|&d| d as i64).collect::<Vec<_>>());
        let dtype = x.dtype;
        self.emit(
            "reshape",
            &[Arg::One("x", &x.name), Arg::One("shape", &s.name)],
            shape,
            dtype,
        )
    }

    pub fn transpose(&mut self, x: &V, perm: &[usize]) -> V {
        let shape: Vec<usize> = perm.iter().map(|&i| x.shape[i]).collect();
        let p = self.int_list(&perm.iter().map(|&d| d as i64).collect::<Vec<_>>());
        self.emit(
            "transpose",
            &[Arg::One("x", &x.name), Arg::One("perm", &p.name)],
            &shape,
            FLOAT16,
        )
    }

    pub fn concat(&mut self, values: &[V], axis: usize) -> V {
        let mut shape = values[0].shape.clone();
        shape[axis] = values.iter().map(|v| v.shape[axis]).sum();
        let dtype = values[0].dtype;
        let axis = self.int(axis as i64);
        let no = self.boolean(false);
        self.emit(
            "concat",
            &[
                Arg::Many("values", values),
                Arg::One("axis", &axis.name),
                Arg::One("interleave", &no.name),
            ],
            &shape,
            dtype,
        )
    }

    /// `x[.., from..to, ..]` along `axis`. A slice of everything is `x`: Core ML cannot build
    /// an execution plan around that operation.
    pub fn slice(&mut self, x: &V, axis: usize, from: usize, to: usize) -> V {
        if from == 0 && to == x.shape[axis] {
            return x.clone();
        }
        let r = x.shape.len();
        let mut begin = vec![0i64; r];
        let mut end: Vec<i64> = x.shape.iter().map(|&d| d as i64).collect();
        begin[axis] = from as i64;
        end[axis] = to as i64;
        let mut shape = x.shape.clone();
        shape[axis] = to - from;
        let begin = self.int_list(&begin);
        let end = self.int_list(&end);
        let stride = self.int_list(&vec![1; r]);
        let no = self.bools(&vec![false; r]);
        self.emit(
            "slice_by_index",
            &[
                Arg::One("x", &x.name),
                Arg::One("begin", &begin.name),
                Arg::One("end", &end.name),
                Arg::One("stride", &stride.name),
                Arg::One("begin_mask", &no.name),
                Arg::One("end_mask", &no.name),
                Arg::One("squeeze_mask", &no.name),
            ],
            &shape,
            FLOAT16,
        )
    }

    pub fn softmax(&mut self, x: &V, axis: usize) -> V {
        let axis = self.int(axis as i64);
        self.emit(
            "softmax",
            &[Arg::One("x", &x.name), Arg::One("axis", &axis.name)],
            &x.shape,
            FLOAT16,
        )
    }

    pub fn mean(&mut self, x: &V, axis: usize) -> V {
        self.reduce("reduce_mean", x, axis)
    }

    pub fn sum(&mut self, x: &V, axis: usize) -> V {
        self.reduce("reduce_sum", x, axis)
    }

    pub fn max(&mut self, x: &V, axis: usize) -> V {
        self.reduce("reduce_max", x, axis)
    }

    fn reduce(&mut self, kind: &str, x: &V, axis: usize) -> V {
        let mut shape = x.shape.clone();
        shape[axis] = 1;
        let axes = self.int_list(&[axis as i64]);
        let keep = self.boolean(true);
        self.emit(
            kind,
            &[
                Arg::One("x", &x.name),
                Arg::One("axes", &axes.name),
                Arg::One("keep_dims", &keep.name),
            ],
            &shape,
            FLOAT16,
        )
    }

    /// `x / sqrt(mean(x^2) + eps)` along `axis`. Written out, since the Neural Engine runs
    /// neither `l2_norm` across one axis nor `reduce_l2_norm`. Numerator and denominator are
    /// both divided by the largest magnitude `m`, which keeps the squares of a large residual
    /// inside float16 while `eps` keeps its weight: it counts for much in a vector as small as
    /// the delta rule's output.
    pub fn rms(&mut self, x: &V, axis: usize, eps: f32) -> Result<V> {
        let size = self.abs(x);
        let largest = self.max(&size, axis);
        let floor = self.scalar(FLOOR)?;
        let largest = self.add(&largest, &floor);
        // `m^-1 x`, computed twice over: the Neural Engine squares a tensor coarsely when both
        // operands of the product are the same one.
        let one = self.scalar(1.0)?;
        let reciprocal = self.div(&one, &largest);
        let again = self.mul(x, &reciprocal);
        let x = self.div(x, &largest);
        // `eps / m^2` as one root over its reciprocal: the Neural Engine gets the square of a
        // small number wrong, and `m^2` alone underflows.
        let root = self.scalar(eps.sqrt())?;
        let over = self.div(&root, &largest);
        let inverse = self.scalar(eps.sqrt().recip())?;
        let under = self.mul(&largest, &inverse);
        let eps = self.div(&over, &under);
        let square = self.mul(&x, &again);
        let mean = self.mean(&square, axis);
        let mean = self.add(&mean, &eps);
        let inverse = self.rsqrt(&mean, 0.0)?;
        Ok(self.mul(&x, &inverse))
    }

    /// Write `model.mlmodel` and the package manifest.
    pub fn finish(mut self, dir: &Path) -> Result<()> {
        let mut header = [0u8; 8];
        header[0..4].copy_from_slice(&self.blobs.to_le_bytes());
        header[4..8].copy_from_slice(&2u32.to_le_bytes());
        self.blob.seek(SeekFrom::Start(0))?;
        self.blob.write_all(&header)?;
        self.blob.flush()?;

        let array = |shape: &[usize], dtype: i64| {
            let dims: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
            let kind = if dtype == INT32 {
                ARRAY_INT32
            } else {
                ARRAY_FLOAT16
            };
            Msg::default().ints(1, &dims).int(2, kind)
        };
        let feature = |name: &str, kind: Msg| Msg::default().str(1, name).msg(3, kind);

        let mut function = Msg::default();
        let mut description = Msg::default();
        for (name, shape, dtype) in &self.inputs {
            function = function.msg(
                1,
                Msg::default()
                    .str(1, name)
                    .msg(2, tensor_type(*dtype, shape)),
            );
            description = description.msg(
                1,
                feature(name, Msg::default().msg(5, array(shape, *dtype))),
            );
        }
        let mut block = Msg::default();
        for out in &self.outputs {
            description = description.msg(
                10,
                feature(
                    &out.name,
                    Msg::default().msg(5, array(&out.shape, out.dtype)),
                ),
            );
            block = block.str(2, &out.name);
        }
        for op in self.ops {
            block = block.msg(3, op);
        }
        let function = function.str(2, "CoreML8").entry(3, "CoreML8", block);
        let program = Msg::default().int(1, 1).entry(2, "main", function);
        // Specification 9 is the iOS 18 / macOS 15 operation set.
        let model = Msg::default()
            .int(1, 9)
            .msg(2, description)
            .msg(502, program);

        let data = dir.join("Data/com.apple.CoreML");
        std::fs::write(data.join("model.mlmodel"), model.0)?;
        let item = |name: &str, path: &str| {
            serde_json::json!({"author": "com.apple.CoreML", "description": name, "name": name,
                "path": format!("com.apple.CoreML/{path}")})
        };
        let manifest = serde_json::json!({
            "fileFormatVersion": "1.0.0",
            "itemInfoEntries": {
                "7E1B0C2A-0000-4000-8000-000000000001": item("model.mlmodel", "model.mlmodel"),
                "7E1B0C2A-0000-4000-8000-000000000002": item("weights", "weights"),
            },
            "rootModelIdentifier": "7E1B0C2A-0000-4000-8000-000000000001",
        });
        std::fs::write(
            dir.join("Manifest.json"),
            serde_json::to_vec_pretty(&manifest)?,
        )?;
        Ok(())
    }
}
