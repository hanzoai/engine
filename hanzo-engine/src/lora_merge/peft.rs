//! PEFT adapter inspection, key parsing/mapping, shape validation, and deterministic hashing.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path};

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use regex::Regex;
use safetensors::tensor::Dtype as StDtype;
use safetensors::SafeTensors;
use sha2::{Digest, Sha256};

use super::math::{ensure_supported_float_dtype, validate_tensor_bytes_finite};
use super::{
    PeftAdapterConfig, SafetensorsIndex, ADAPTER_CONFIG_FILENAME, ADAPTER_INDEX_FILENAME,
    IO_BUF_BYTES, MODEL_INDEX_FILENAME, SINGLE_ADAPTER_FILENAME, SINGLE_MODEL_FILENAME,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoraSide {
    A,
    B,
}

#[derive(Debug)]
struct ParsedPeftKey {
    module: String,
    side: LoraSide,
}

#[derive(Clone, Debug)]
pub(crate) struct TensorLocator {
    pub(crate) shard_idx: usize,
    pub(crate) key: String,
    pub(crate) dtype: StDtype,
    pub(crate) shape: Vec<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct AdapterPair {
    pub(crate) module: String,
    pub(crate) a: TensorLocator,
    pub(crate) b: TensorLocator,
    pub(crate) rank: usize,
    pub(crate) alpha: f64,
    pub(crate) effective_scale: f64,
}

pub(crate) struct LoadedAdapter {
    pub(crate) config: PeftAdapterConfig,
    pub(crate) mmaps: Vec<Mmap>,
    pub(crate) pairs: BTreeMap<String, AdapterPair>,
    pub(crate) adapter_sha256: String,
}

pub(crate) struct BaseCheckpoint {
    pub(crate) sharded: bool,
    pub(crate) shards: Vec<String>,
    pub(crate) weight_map: BTreeMap<String, String>,
    pub(crate) index_metadata: serde_json::Map<String, serde_json::Value>,
}

fn validate_relative_shard_name(name: &str) -> Result<()> {
    let p = Path::new(name);
    let mut comps = p.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => bail!(
            "invalid shard filename `{name}`: must be a plain filename without path traversal"
        ),
    }
}

pub(crate) fn inspect_base_checkpoint(base_dir: &Path) -> Result<BaseCheckpoint> {
    let index_path = base_dir.join(MODEL_INDEX_FILENAME);
    if index_path.is_file() {
        let raw = fs::read_to_string(&index_path)
            .with_context(|| format!("failed to read {}", index_path.display()))?;
        let index: SafetensorsIndex = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", index_path.display()))?;
        ensure!(
            !index.weight_map.is_empty(),
            "{} has an empty weight_map",
            index_path.display()
        );
        let mut shard_set: BTreeSet<String> = BTreeSet::new();
        for shard in index.weight_map.values() {
            validate_relative_shard_name(shard)?;
            let full = base_dir.join(shard);
            ensure!(
                full.is_file(),
                "base checkpoint shard `{shard}` referenced by {} does not exist",
                MODEL_INDEX_FILENAME
            );
            shard_set.insert(shard.clone());
        }
        return Ok(BaseCheckpoint {
            sharded: true,
            shards: shard_set.into_iter().collect(),
            weight_map: index.weight_map,
            index_metadata: index.metadata,
        });
    }

    let single_path = base_dir.join(SINGLE_MODEL_FILENAME);
    ensure!(
        single_path.is_file(),
        "{} contains neither {} nor {}",
        base_dir.display(),
        MODEL_INDEX_FILENAME,
        SINGLE_MODEL_FILENAME
    );
    let file = File::open(&single_path)?;
    let mmap = unsafe { Mmap::map(&file) }?;
    let (_, meta) = SafeTensors::read_metadata(&mmap)
        .with_context(|| format!("invalid safetensors header in {}", single_path.display()))?;
    let mut weight_map = BTreeMap::new();
    for name in meta.tensors().keys() {
        weight_map.insert(name.clone(), SINGLE_MODEL_FILENAME.to_string());
    }
    ensure!(
        !weight_map.is_empty(),
        "{} contains zero tensors",
        single_path.display()
    );

    Ok(BaseCheckpoint {
        sharded: false,
        shards: vec![SINGLE_MODEL_FILENAME.to_string()],
        weight_map,
        index_metadata: serde_json::Map::new(),
    })
}

pub(crate) fn load_peft_adapter(adapter_dir: &Path, user_scale: f64) -> Result<LoadedAdapter> {
    let cfg_path = adapter_dir.join(ADAPTER_CONFIG_FILENAME);
    let cfg_bytes =
        fs::read(&cfg_path).with_context(|| format!("failed to read {}", cfg_path.display()))?;
    let config: PeftAdapterConfig = serde_json::from_slice(&cfg_bytes)
        .with_context(|| format!("failed to parse {}", cfg_path.display()))?;
    config.validate()?;

    let index_path = adapter_dir.join(ADAPTER_INDEX_FILENAME);
    let shard_names: Vec<String> = if index_path.is_file() {
        let raw = fs::read_to_string(&index_path)?;
        let index: SafetensorsIndex = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", index_path.display()))?;
        ensure!(
            !index.weight_map.is_empty(),
            "{} has an empty weight_map",
            index_path.display()
        );
        let mut unique = BTreeSet::new();
        for s in index.weight_map.values() {
            validate_relative_shard_name(s)?;
            unique.insert(s.clone());
        }
        unique.into_iter().collect()
    } else {
        let single = adapter_dir.join(SINGLE_ADAPTER_FILENAME);
        ensure!(
            single.is_file(),
            "{} contains neither {} nor {}",
            adapter_dir.display(),
            ADAPTER_INDEX_FILENAME,
            SINGLE_ADAPTER_FILENAME
        );
        vec![SINGLE_ADAPTER_FILENAME.to_string()]
    };

    let mut hasher = Sha256::new();
    hasher.update(b"hanzo.lora_merge.adapter.v1\0");
    hash_labeled_bytes(&mut hasher, ADAPTER_CONFIG_FILENAME, &cfg_bytes);
    if index_path.is_file() {
        let idx_bytes = fs::read(&index_path)?;
        hash_labeled_bytes(&mut hasher, ADAPTER_INDEX_FILENAME, &idx_bytes);
    }

    let mut mmaps: Vec<Mmap> = Vec::with_capacity(shard_names.len());
    let mut partial: BTreeMap<String, (Option<TensorLocator>, Option<TensorLocator>)> =
        BTreeMap::new();

    for (shard_idx, shard_name) in shard_names.iter().enumerate() {
        let shard_path = adapter_dir.join(shard_name);
        let file = File::open(&shard_path)
            .with_context(|| format!("failed to open adapter shard {}", shard_path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap adapter shard {}", shard_path.display()))?;
        hash_labeled_bytes(&mut hasher, shard_name, &mmap);

        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to deserialize adapter {}", shard_path.display()))?;
        let mut keys: Vec<String> = st.names().into_iter().map(str::to_string).collect();
        keys.sort();
        for key in keys {
            let parsed = parse_peft_key(&key)?;
            let tv = st.tensor(&key)?;
            ensure_supported_float_dtype(tv.dtype(), &key)?;
            ensure!(
                tv.shape().len() == 2 || tv.shape().len() == 3,
                "adapter tensor `{key}` must be 2D or 3D, got shape {:?}",
                tv.shape()
            );
            validate_tensor_bytes_finite(tv.dtype(), tv.data(), &key)?;

            let loc = TensorLocator {
                shard_idx,
                key: key.clone(),
                dtype: tv.dtype(),
                shape: tv.shape().to_vec(),
            };
            let entry = partial.entry(parsed.module.clone()).or_insert((None, None));
            let slot = match parsed.side {
                LoraSide::A => &mut entry.0,
                LoraSide::B => &mut entry.1,
            };
            ensure!(
                slot.replace(loc).is_none(),
                "duplicate {:?} tensor for adapter module `{}` (key `{key}`)",
                parsed.side,
                parsed.module
            );
        }
        mmaps.push(mmap);
    }

    ensure!(
        !partial.is_empty(),
        "adapter {} contains zero LoRA tensors",
        adapter_dir.display()
    );

    let mut pairs = BTreeMap::new();
    for (module, (a_opt, b_opt)) in partial {
        let a = a_opt.with_context(|| format!("adapter module `{module}` is missing lora_A"))?;
        let b = b_opt.with_context(|| format!("adapter module `{module}` is missing lora_B"))?;
        let (rank, alpha, effective_scale) = config.resolve_module_scaling(&module, user_scale)?;
        validate_adapter_pair_shapes(&module, &a, &b, rank)?;
        pairs.insert(
            module.clone(),
            AdapterPair {
                module,
                a,
                b,
                rank,
                alpha,
                effective_scale,
            },
        );
    }

    let adapter_sha256 = hex::encode(hasher.finalize());
    Ok(LoadedAdapter {
        config,
        mmaps,
        pairs,
        adapter_sha256,
    })
}

/// Parse a PEFT adapter safetensors key into `(module_name, LoraSide)`.
fn parse_peft_key(key: &str) -> Result<ParsedPeftKey> {
    let stripped = key.strip_prefix("base_model.model.").unwrap_or(key);
    for (marker, side) in [(".lora_A.", LoraSide::A), (".lora_B.", LoraSide::B)] {
        if let Some((module, tail)) = stripped.rsplit_once(marker) {
            ensure!(
                !module.is_empty(),
                "invalid adapter key `{key}`: empty module"
            );
            let valid_tail = tail == "weight"
                || (tail.ends_with(".weight") && {
                    let adapter_name = &tail[..tail.len() - ".weight".len()];
                    !adapter_name.is_empty() && !adapter_name.contains('.')
                });
            ensure!(
                valid_tail,
                "unsupported adapter key suffix `{tail}` in `{key}`"
            );
            return Ok(ParsedPeftKey {
                module: module.to_string(),
                side,
            });
        }
    }
    bail!(
        "unexpected non-LoRA tensor key `{key}` in adapter \
         (expected `<module>.lora_A[.adapter].weight` or `<module>.lora_B[.adapter].weight`)"
    );
}

/// Match a module name against a PEFT `rank_pattern` or `alpha_pattern` map.
///
/// Priority: exact match > longest `.`-delimited suffix match > longest regex match.
pub(crate) fn resolve_pattern_override<T: Copy>(
    patterns: &BTreeMap<String, T>,
    module_name: &str,
) -> Result<Option<T>> {
    if patterns.is_empty() {
        return Ok(None);
    }
    if let Some(&val) = patterns.get(module_name) {
        return Ok(Some(val));
    }
    let mut best_suffix: Option<(usize, T)> = None;
    for (pat, &val) in patterns {
        let suffix = format!(".{pat}");
        if module_name.ends_with(&suffix) {
            let len = pat.len();
            if best_suffix.is_none_or(|(best_len, _)| len > best_len) {
                best_suffix = Some((len, val));
            }
        }
    }
    if let Some((_, val)) = best_suffix {
        return Ok(Some(val));
    }
    let mut best_regex: Option<(usize, T)> = None;
    for (pat, &val) in patterns {
        let anchored = format!(r"(?:^|\.)(?:{pat})$");
        let re = Regex::new(&anchored)
            .with_context(|| format!("invalid regex `{pat}` in adapter_config.json pattern"))?;
        if re.is_match(module_name) {
            let len = pat.len();
            if best_regex.is_none_or(|(best_len, _)| len > best_len) {
                best_regex = Some((len, val));
            }
        }
    }
    Ok(best_regex.map(|(_, val)| val))
}

pub(crate) fn match_adapter_keys(
    pairs: &BTreeMap<String, AdapterPair>,
    base: &BaseCheckpoint,
) -> Result<(BTreeMap<String, AdapterPair>, Vec<String>)> {
    let mut matched: BTreeMap<String, AdapterPair> = BTreeMap::new();
    let mut unmatched: Vec<String> = Vec::new();

    for (module, pair) in pairs {
        match resolve_base_tensor_name(module, &base.weight_map)? {
            Some(base_key) => {
                if let Some(prev) = matched.insert(base_key.clone(), pair.clone()) {
                    bail!(
                        "multiple adapter modules (`{}` and `{}`) resolved to the same base tensor `{base_key}`",
                        prev.module,
                        pair.module
                    );
                }
            }
            None => unmatched.push(module.clone()),
        }
    }
    Ok((matched, unmatched))
}

fn resolve_base_tensor_name(
    module: &str,
    base_weight_map: &BTreeMap<String, String>,
) -> Result<Option<String>> {
    let mut direct_candidates: Vec<String> = Vec::with_capacity(8);
    direct_candidates.push(format!("{module}.weight"));
    direct_candidates.push(module.to_string());

    if let Some(rest) = module.strip_prefix("model.") {
        direct_candidates.push(format!("model.language_model.{rest}.weight"));
        direct_candidates.push(format!("model.language_model.{rest}"));
        direct_candidates.push(format!("{rest}.weight"));
        direct_candidates.push(rest.to_string());
    } else {
        direct_candidates.push(format!("model.{module}.weight"));
        direct_candidates.push(format!("model.{module}"));
        direct_candidates.push(format!("model.language_model.{module}.weight"));
        direct_candidates.push(format!("model.language_model.{module}"));
    }

    for cand in direct_candidates {
        if base_weight_map.contains_key(&cand) {
            return Ok(Some(cand));
        }
    }

    let suffix_weight = format!(".{module}.weight");
    let suffix_matches: Vec<&String> = base_weight_map
        .keys()
        .filter(|k| k.ends_with(&suffix_weight))
        .collect();
    match suffix_matches.as_slice() {
        [only] => Ok(Some((*only).clone())),
        [] => Ok(None),
        many => {
            bail!("adapter module `{module}` ambiguously matches multiple base tensors: {many:?}")
        }
    }
}

fn validate_adapter_pair_shapes(
    module: &str,
    a: &TensorLocator,
    b: &TensorLocator,
    expected_rank: usize,
) -> Result<()> {
    ensure!(
        a.shape.len() == b.shape.len(),
        "adapter module `{module}` rank dimensionality mismatch: lora_A={:?}, lora_B={:?}",
        a.shape,
        b.shape
    );
    match (a.shape.as_slice(), b.shape.as_slice()) {
        ([r_a, in_dim], [out_dim, r_b]) => {
            ensure!(
                *r_a == expected_rank && *r_b == expected_rank,
                "adapter module `{module}` LoRA rank mismatch: lora_A={:?}, lora_B={:?}, expected r={expected_rank}",
                a.shape,
                b.shape
            );
            ensure!(
                *in_dim > 0 && *out_dim > 0,
                "adapter module `{module}` has zero dimension: lora_A={:?}, lora_B={:?}",
                a.shape,
                b.shape
            );
        }
        ([e_a, r_a, in_dim], [e_b, out_dim, r_b]) => {
            ensure!(
                *e_a == *e_b && *e_a > 0,
                "adapter module `{module}` expert count mismatch: lora_A={:?}, lora_B={:?}",
                a.shape,
                b.shape
            );
            ensure!(
                *r_a == expected_rank && *r_b == expected_rank,
                "adapter module `{module}` LoRA rank mismatch: lora_A={:?}, lora_B={:?}, expected r={expected_rank}",
                a.shape,
                b.shape
            );
            ensure!(
                *in_dim > 0 && *out_dim > 0,
                "adapter module `{module}` has zero dimension: lora_A={:?}, lora_B={:?}",
                a.shape,
                b.shape
            );
        }
        _ => bail!(
            "adapter module `{module}` unsupported shapes: lora_A={:?}, lora_B={:?}",
            a.shape,
            b.shape
        ),
    }
    Ok(())
}

pub(crate) fn validate_base_and_adapter_shapes(
    base_name: &str,
    base_dtype: StDtype,
    base_shape: &[usize],
    pair: &AdapterPair,
) -> Result<()> {
    ensure_supported_float_dtype(base_dtype, base_name)?;
    ensure!(
        base_shape.len() == pair.a.shape.len(),
        "dimension rank mismatch for `{base_name}`: base={base_shape:?}, lora_A={:?}, lora_B={:?}",
        pair.a.shape,
        pair.b.shape
    );
    match (base_shape, pair.a.shape.as_slice(), pair.b.shape.as_slice()) {
        ([w_out, w_in], [_r_a, a_in], [b_out, _r_b]) => {
            ensure!(
                w_out == b_out && w_in == a_in,
                "dimension mismatch for `{base_name}`: base=[{w_out}, {w_in}], lora_B={:?}, lora_A={:?}",
                pair.b.shape,
                pair.a.shape
            );
        }
        ([w_e, w_out, w_in], [a_e, _r_a, a_in], [b_e, b_out, _r_b]) => {
            ensure!(
                w_e == a_e && w_e == b_e && w_out == b_out && w_in == a_in,
                "dimension mismatch for 3D tensor `{base_name}`: base=[{w_e}, {w_out}, {w_in}], lora_B={:?}, lora_A={:?}",
                pair.b.shape,
                pair.a.shape
            );
        }
        _ => bail!("unsupported tensor rank for `{base_name}`: shape={base_shape:?}"),
    }
    Ok(())
}

pub(crate) fn usize_to_f64(value: usize, label: &str) -> Result<f64> {
    let v =
        u32::try_from(value).with_context(|| format!("{label} value {value} exceeds u32::MAX"))?;
    Ok(f64::from(v))
}

pub(crate) fn sha256_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    let mut file =
        File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; IO_BUF_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn hash_labeled_bytes(hasher: &mut Sha256, label: &str, bytes: &[u8]) {
    hasher.update(label.as_bytes());
    hasher.update([0u8]);
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

pub(crate) fn compute_checkpoint_digest(
    dir: &Path,
    shards_sha: &BTreeMap<String, String>,
    domain: &str,
) -> Result<String> {
    let mut hasher = Sha256::new();
    hasher.update(format!("hanzo.lora_merge.{domain}.v1\0").as_bytes());
    let cfg_path = dir.join("config.json");
    if cfg_path.is_file() {
        let cfg_bytes = fs::read(&cfg_path)?;
        hash_labeled_bytes(&mut hasher, "config.json", &cfg_bytes);
    }
    for (shard, sha) in shards_sha {
        hash_labeled_bytes(&mut hasher, shard, sha.as_bytes());
    }
    Ok(hex::encode(hasher.finalize()))
}

pub(crate) fn compute_output_digest(
    out_dir: &Path,
    shards_sha: &BTreeMap<String, String>,
    sharded: bool,
) -> Result<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"hanzo.lora_merge.output.v1\0");
    if sharded {
        let idx_bytes = fs::read(out_dir.join(MODEL_INDEX_FILENAME))?;
        hash_labeled_bytes(&mut hasher, MODEL_INDEX_FILENAME, &idx_bytes);
    }
    for (shard, sha) in shards_sha {
        hash_labeled_bytes(&mut hasher, shard, sha.as_bytes());
    }
    Ok(hex::encode(hasher.finalize()))
}
