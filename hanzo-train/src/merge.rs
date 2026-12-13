//! Merge a LoRA adapter into a quantized GGUF.
//!
//! Each adapted weight becomes `base + scale * up @ down`, quantized back to the type the GGUF
//! already stores it in, so the file keeps its size and every other byte. A weight is written only
//! if the GGUF's copy matches the base, which catches a wrong checkpoint or a wrong name.

use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File, OpenOptions},
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use anyhow::{bail, ensure, Context, Result};
use hanzo_ml::{
    quantized::{gguf_file, QTensor},
    safetensors::MmapedSafetensors,
    DType, Device, Tensor,
};
use serde_json::{Map, Value};

/// Relative error above which a GGUF tensor is not a quantization of the base weight.
const MATCH: f32 = 0.5;

#[derive(Debug)]
pub struct MergeReport {
    pub tensors: usize,
    /// Largest relative error between a GGUF tensor and its base weight.
    pub worst_match: f32,
}

/// The LoRA factors of one module: `up` is `[out, r]`, `down` is `[r, in]`.
#[derive(Default)]
struct Factors {
    up: Option<Tensor>,
    down: Option<Tensor>,
}

/// A safetensors checkpoint with an index.
struct Base {
    dir: PathBuf,
    map: Map<String, Value>,
    shards: HashMap<String, MmapedSafetensors>,
}

impl Base {
    fn open(dir: &Path) -> Result<Self> {
        let mut index = json(&dir.join("model.safetensors.index.json"))?;
        let Value::Object(map) = index["weight_map"].take() else {
            bail!("{}: index has no weight_map", dir.display());
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            map,
            shards: HashMap::new(),
        })
    }

    fn weight(&mut self, module: &str) -> Result<Tensor> {
        let suffix = format!(".{module}.weight");
        let mut keys = self.map.keys().filter(|k| k.ends_with(&suffix));
        let (Some(key), None) = (keys.next(), keys.next()) else {
            bail!("the base needs exactly one weight ending {suffix}");
        };
        let shard = self.map[key].as_str().context("shard name")?.to_string();
        if !self.shards.contains_key(&shard) {
            let file = unsafe { MmapedSafetensors::new(self.dir.join(&shard))? };
            self.shards.insert(shard.clone(), file);
        }
        Ok(self.shards[&shard]
            .load(key, &Device::Cpu)?
            .to_dtype(DType::F32)?)
    }
}

fn json(path: &Path) -> Result<Value> {
    let text = fs::read_to_string(path).with_context(|| path.display().to_string())?;
    Ok(serde_json::from_str(&text)?)
}

/// Factors by module (`layers.24.self_attn.q_proj`) and their scale, from a PEFT directory
/// (`lora_A` is `[r, in]`) or an MLX one (`lora_a` is `[in, r]`).
fn adapter(dir: &Path) -> Result<(BTreeMap<String, Factors>, f64)> {
    let config = json(&dir.join("adapter_config.json"))?;
    let scale = match config["lora_parameters"]["scale"].as_f64() {
        Some(scale) => scale,
        None => {
            let rank = config["r"].as_f64().context("adapter has no rank")?;
            let alpha = config["lora_alpha"]
                .as_f64()
                .context("adapter has no alpha")?;
            alpha / rank
        }
    };
    let file = ["adapter_model.safetensors", "adapters.safetensors"]
        .iter()
        .map(|name| dir.join(name))
        .find(|path| path.exists())
        .with_context(|| format!("no adapter weights in {}", dir.display()))?;
    let weights = unsafe { MmapedSafetensors::new(file)? };

    let mut modules: BTreeMap<String, Factors> = BTreeMap::new();
    for (key, _) in weights.tensors() {
        let (module, factor) = key
            .find("layers.")
            .and_then(|at| key[at..].split_once(".lora_"))
            .with_context(|| format!("unexpected adapter key {key}"))?;
        let tensor = weights.load(&key, &Device::Cpu)?.to_dtype(DType::F32)?;
        let slot = modules.entry(module.to_string()).or_default();
        match factor {
            "A.weight" => slot.down = Some(tensor),
            "B.weight" => slot.up = Some(tensor),
            "a" => slot.down = Some(tensor.t()?.contiguous()?),
            "b" => slot.up = Some(tensor.t()?.contiguous()?),
            _ => bail!("unexpected adapter key {key}"),
        }
    }
    ensure!(!modules.is_empty(), "the adapter is empty");
    Ok((modules, scale))
}

/// The name llama.cpp's converter gives a Qwen MoE decoder module.
fn gguf_name(module: &str) -> Result<String> {
    let (layer, part) = module
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
        .with_context(|| format!("unexpected module {module}"))?;
    let part = match part {
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        "linear_attn.out_proj" => "ssm_out",
        "mlp.shared_expert.gate_proj" => "ffn_gate_shexp",
        "mlp.shared_expert.up_proj" => "ffn_up_shexp",
        "mlp.shared_expert.down_proj" => "ffn_down_shexp",
        _ => bail!("no GGUF name for module {module}"),
    };
    Ok(format!("blk.{layer}.{part}.weight"))
}

fn relative_error(a: &Tensor, b: &Tensor) -> Result<f32> {
    let error = (a - b)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let norm = b.sqr()?.sum_all()?.to_scalar::<f32>()?;
    Ok((error / norm).sqrt())
}

/// Write `gguf` with `adapter_dir` merged in to `out`. `base_dir` is the checkpoint `gguf` came from.
pub fn merge(gguf: &Path, base_dir: &Path, adapter_dir: &Path, out: &Path) -> Result<MergeReport> {
    ensure!(!out.exists(), "{} exists", out.display());
    let (modules, scale) = adapter(adapter_dir)?;
    let mut base = Base::open(base_dir)?;
    let mut source = File::open(gguf).with_context(|| gguf.display().to_string())?;
    let content = gguf_file::Content::read(&mut source)?;

    // Every weight is checked and quantized before anything is written.
    let mut patches = Vec::with_capacity(modules.len());
    let mut worst_match = 0f32;
    for (module, factors) in &modules {
        let name = gguf_name(module)?;
        let info = content
            .tensor_infos
            .get(&name)
            .with_context(|| format!("{name} is not in the GGUF"))?;
        let weight = base.weight(module)?;
        let current = content.tensor(&mut source, &name, &Device::Cpu)?;
        ensure!(
            current.shape() == weight.shape(),
            "{name} is {:?} in the GGUF and {:?} in the base",
            current.shape(),
            weight.shape()
        );
        let error = relative_error(&current.dequantize(&Device::Cpu)?, &weight)?;
        ensure!(error < MATCH, "{name} does not match the base ({error:.2})");
        worst_match = worst_match.max(error);

        let (Some(up), Some(down)) = (&factors.up, &factors.down) else {
            bail!("{module} is missing a LoRA factor");
        };
        let merged = (weight + (up.matmul(down)? * scale)?)?;
        let quantized = QTensor::quantize(&merged, info.ggml_dtype)?;
        let bytes = quantized.data()?;
        ensure!(
            bytes.len() == current.data()?.len(),
            "{name} changed size when quantized"
        );
        patches.push((content.tensor_data_offset + info.offset, bytes.into_owned()));
    }

    let part = out.with_extension("part");
    fs::copy(gguf, &part)?;
    let mut target = OpenOptions::new().write(true).open(&part)?;
    for (at, bytes) in &patches {
        target.seek(SeekFrom::Start(*at))?;
        target.write_all(bytes)?;
    }
    target.sync_all()?;
    fs::rename(&part, out)?;
    Ok(MergeReport {
        tensors: modules.len(),
        worst_match,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::quantized::GgmlDType;

    const OUT: usize = 32;
    const IN: usize = 64;
    const RANK: usize = 4;

    fn random(shape: (usize, usize), std: f32) -> Tensor {
        Tensor::randn(0f32, std, shape, &Device::Cpu).unwrap()
    }

    fn save(path: &Path, tensors: &[(&str, &Tensor)]) {
        let map: HashMap<&str, Tensor> = tensors.iter().map(|(k, t)| (*k, (*t).clone())).collect();
        hanzo_ml::safetensors::save(&map, path).unwrap();
    }

    /// A base checkpoint, its Q8_0 GGUF and an MLX or PEFT adapter; returns the expected weight.
    fn fixture(dir: &Path, mlx: bool) -> Tensor {
        let weight = random((OUT, IN), 1.0);
        let other = random((OUT, IN), 1.0);
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.layers.0.self_attn.q_proj.weight":"w.safetensors"}}"#,
        )
        .unwrap();
        save(
            &dir.join("w.safetensors"),
            &[("model.layers.0.self_attn.q_proj.weight", &weight)],
        );

        let q = QTensor::quantize(&weight, GgmlDType::Q8_0).unwrap();
        let untouched = QTensor::quantize(&other, GgmlDType::Q8_0).unwrap();
        let mut file = File::create(dir.join("in.gguf")).unwrap();
        gguf_file::write(
            &mut file,
            &[],
            &[("blk.0.attn_q.weight", &q), ("other.weight", &untouched)],
        )
        .unwrap();

        let down = random((RANK, IN), 0.5);
        let up = random((OUT, RANK), 0.5);
        let scale = 2.0;
        if mlx {
            fs::write(
                dir.join("adapter_config.json"),
                r#"{"lora_parameters":{"rank":4,"scale":2.0}}"#,
            )
            .unwrap();
            let a = down.t().unwrap().contiguous().unwrap();
            let b = up.t().unwrap().contiguous().unwrap();
            save(
                &dir.join("adapters.safetensors"),
                &[
                    ("model.layers.0.self_attn.q_proj.lora_a", &a),
                    ("model.layers.0.self_attn.q_proj.lora_b", &b),
                ],
            );
        } else {
            fs::write(dir.join("adapter_config.json"), r#"{"r":4,"lora_alpha":8}"#).unwrap();
            save(
                &dir.join("adapter_model.safetensors"),
                &[
                    (
                        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                        &down,
                    ),
                    (
                        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                        &up,
                    ),
                ],
            );
        }
        (weight + (up.matmul(&down).unwrap() * scale).unwrap()).unwrap()
    }

    fn read(path: &Path, name: &str) -> QTensor {
        let mut file = File::open(path).unwrap();
        let content = gguf_file::Content::read(&mut file).unwrap();
        content.tensor(&mut file, name, &Device::Cpu).unwrap()
    }

    #[test]
    fn merges_mlx_and_peft_adapters() {
        for mlx in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let expected = fixture(dir.path(), mlx);
            let (input, out) = (dir.path().join("in.gguf"), dir.path().join("out.gguf"));
            let report = merge(&input, dir.path(), dir.path(), &out).unwrap();
            assert_eq!(report.tensors, 1);

            let merged = read(&out, "blk.0.attn_q.weight")
                .dequantize(&Device::Cpu)
                .unwrap();
            assert!(relative_error(&merged, &expected).unwrap() < 0.02);
            assert_eq!(
                read(&out, "other.weight").data().unwrap(),
                read(&input, "other.weight").data().unwrap()
            );
            assert_eq!(
                fs::metadata(&out).unwrap().len(),
                fs::metadata(&input).unwrap().len()
            );
        }
    }

    #[test]
    fn names_each_attention_kind() {
        let name = |module| gguf_name(module).unwrap();
        assert_eq!(
            name("layers.24.linear_attn.out_proj"),
            "blk.24.ssm_out.weight"
        );
        assert_eq!(
            name("layers.27.self_attn.o_proj"),
            "blk.27.attn_output.weight"
        );
    }

    #[test]
    fn refuses_another_base() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path(), true);
        save(
            &dir.path().join("w.safetensors"),
            &[(
                "model.layers.0.self_attn.q_proj.weight",
                &random((OUT, IN), 1.0),
            )],
        );
        let out = dir.path().join("out.gguf");
        let error = merge(&dir.path().join("in.gguf"), dir.path(), dir.path(), &out).unwrap_err();
        assert!(error.to_string().contains("does not match"), "{error}");
        assert!(!out.exists());
    }
}
