#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Programmable sparse N-gram memory overlays, EngramEdit, and MoDE (Mixture of Diverse Experts)
//! runtime for Zen7.
//!
//! Preserves the immutable pretrained Qwen4/Zen7 PLE table `E_0` and composes independently
//! mountable, versioned, MVCC-isolated memory banks:
//!
//! ```text
//! E_effective(k) = E_0(k) + Σ_{j=1..M} g_j(h, k) · ΔE_j(k)
//! ```
//!
//! Every mount, update, deletion, or rollback advances a monotone MVCC revision (`overlay_rev: u32`)
//! compatible with [`crate::kv_cache::hybrid_contract::HybridPrefixProvenance::overlay_rev`],
//! preventing stale hybrid KV/GDN/Conv1D prefix reuse across memory revisions.

pub mod solver;

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

use hanzo_ml::{bail, DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};

const HMEM_MAGIC: &[u8; 4] = b"HMEM";
const HMEM_VERSION: u32 = 1;

/// Storage precision for sparse N-gram row deltas `ΔE_j(k)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RowQuant {
    F32,
    Int8,
    Int4,
}

/// One quantized sparse row delta `ΔE_j(k)` of width `head_width`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantizedDeltaRow {
    pub quant: RowQuant,
    pub width: usize,
    pub scale: f32,
    /// Raw payload bytes:
    /// - `F32`: `4 * width` little-endian f32 bytes
    /// - `Int8`: `width` signed i8 bytes (`val = q * scale`)
    /// - `Int4`: `width.div_ceil(2)` packed signed 4-bit nibbles (`[-7, +7]`, `val = q * scale`)
    pub payload: Vec<u8>,
}

impl QuantizedDeltaRow {
    pub fn encode(vals: &[f32], quant: RowQuant) -> Self {
        let width = vals.len();
        match quant {
            RowQuant::F32 => {
                let mut payload = Vec::with_capacity(width * 4);
                for &v in vals {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
                Self {
                    quant,
                    width,
                    scale: 1.0,
                    payload,
                }
            }
            RowQuant::Int8 => {
                let max_abs = vals.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                let scale = if max_abs > 1e-12 {
                    max_abs / 127.0
                } else {
                    1.0
                };
                let payload = vals
                    .iter()
                    .map(|&v| {
                        let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                        q as u8
                    })
                    .collect();
                Self {
                    quant,
                    width,
                    scale,
                    payload,
                }
            }
            RowQuant::Int4 => {
                let max_abs = vals.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                let scale = if max_abs > 1e-12 { max_abs / 7.0 } else { 1.0 };
                let mut payload = vec![0u8; width.div_ceil(2)];
                for (i, &v) in vals.iter().enumerate() {
                    let q = ((v / scale).round().clamp(-7.0, 7.0) as i8 + 8) as u8; // bias +8 -> [1..=15]
                    if i % 2 == 0 {
                        payload[i / 2] |= q & 0x0F;
                    } else {
                        payload[i / 2] |= (q & 0x0F) << 4;
                    }
                }
                Self {
                    quant,
                    width,
                    scale,
                    payload,
                }
            }
        }
    }

    /// Accumulate `gain * ΔE(k)` into `dst[0..width]`.
    pub fn accumulate_into(&self, dst: &mut [f32], gain: f32) {
        if gain == 0.0 {
            return;
        }
        let n = self.width.min(dst.len());
        match self.quant {
            RowQuant::F32 => {
                for i in 0..n {
                    let off = i * 4;
                    let v = f32::from_le_bytes([
                        self.payload[off],
                        self.payload[off + 1],
                        self.payload[off + 2],
                        self.payload[off + 3],
                    ]);
                    dst[i] += gain * v;
                }
            }
            RowQuant::Int8 => {
                let gs = gain * self.scale;
                for i in 0..n {
                    dst[i] += gs * (self.payload[i] as i8 as f32);
                }
            }
            RowQuant::Int4 => {
                let gs = gain * self.scale;
                for i in 0..n {
                    let byte = self.payload[i / 2];
                    let nib = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                    let q = (nib as i32) - 8;
                    dst[i] += gs * (q as f32);
                }
            }
        }
    }

    pub fn decode(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.width];
        self.accumulate_into(&mut out, 1.0);
        out
    }

    pub fn byte_len(&self) -> usize {
        self.payload.len() + 16
    }
}

/// MoDE contextual gate `g_j(h, k)` for one memory bank.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MoDEGate {
    /// Fixed scalar weight `α_j` (no hidden-state routing cost).
    Constant { gain: f32 },
    /// Contextual gate `α_j · σ(<rms(h), r_j> / (τ_j · sqrt(d)) + b_j)`.
    Contextual {
        router_key: Vec<f32>,
        temperature: f32,
        bias: f32,
        gain: f32,
    },
}

impl MoDEGate {
    pub fn evaluate(&self, h_mean: Option<&[f32]>) -> f32 {
        match self {
            Self::Constant { gain } => *gain,
            Self::Contextual {
                router_key,
                temperature,
                bias,
                gain,
            } => {
                let Some(h) = h_mean else {
                    return *gain * sigmoid_f32(*bias);
                };
                let d = h.len().min(router_key.len());
                if d == 0 {
                    return *gain * sigmoid_f32(*bias);
                }
                let mut sq = 0.0f32;
                let mut dot = 0.0f32;
                for i in 0..d {
                    let hi = h[i];
                    sq += hi * hi;
                    dot += hi * router_key[i];
                }
                let rms = (sq / d as f32 + 1e-6).sqrt();
                let logit = (dot / (rms * (d as f32).sqrt())) / temperature.max(1e-4) + *bias;
                *gain * sigmoid_f32(logit)
            }
        }
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Reversible low-rank weight-space delta `ΔW = U V^T` (`[d_out × rank]`, `[d_in × rank]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowRankWeightDelta {
    pub d_out: usize,
    pub d_in: usize,
    pub rank: usize,
    /// Row-major `d_out × rank`.
    pub u: Vec<f32>,
    /// Row-major `d_in × rank`.
    pub v: Vec<f32>,
}

impl LowRankWeightDelta {
    /// Apply `gain * (U (V^T x))` for a single vector `x [d_in]`, adding into `out [d_out]`.
    pub fn add_matvec(&self, x: &[f32], gain: f32, out: &mut [f32]) {
        if self.rank == 0 || gain == 0.0 || x.len() != self.d_in || out.len() != self.d_out {
            return;
        }
        let mut z = vec![0.0f32; self.rank];
        for i in 0..self.d_in {
            let xi = x[i];
            if xi == 0.0 {
                continue;
            }
            let row = &self.v[i * self.rank..(i + 1) * self.rank];
            for r in 0..self.rank {
                z[r] += xi * row[r];
            }
        }
        for o in 0..self.d_out {
            let row = &self.u[o * self.rank..(o + 1) * self.rank];
            let mut acc = 0.0f32;
            for r in 0..self.rank {
                acc += row[r] * z[r];
            }
            out[o] += gain * acc;
        }
    }
}

/// Provenance record linking a compiled memory bank back to authoritative source revisions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BankProvenance {
    pub source_repo: String,
    pub git_commit: String,
    pub created_at_utc: String,
    pub compiler_version: String,
    pub entry_count: usize,
    pub collision_count: usize,
    pub notes: String,
}

/// One independently mountable, versioned programmable memory bank (`.hmem`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryBank {
    pub bank_id: String,
    pub namespace: String,
    pub version: u32,
    pub head_width: usize,
    pub quant: RowQuant,
    pub gate: MoDEGate,
    pub provenance: BankProvenance,
    /// Sparse map from hashed PLE table row id (`u32`) to quantized row delta `ΔE_j(row)`.
    pub rows: HashMap<u32, QuantizedDeltaRow>,
    /// Optional lossless symbol/key -> L3 source pointer metadata (e.g. `repo@sha:path#L10-L25`).
    pub symbol_index: HashMap<String, String>,
    /// Optional reversible EngramEdit low-rank delta on `blk.{ple}.ple_value`.
    pub value_proj_delta: Option<LowRankWeightDelta>,
}

impl MemoryBank {
    pub fn new(
        bank_id: impl Into<String>,
        namespace: impl Into<String>,
        head_width: usize,
        quant: RowQuant,
        gate: MoDEGate,
    ) -> Self {
        Self {
            bank_id: bank_id.into(),
            namespace: namespace.into(),
            version: 1,
            head_width,
            quant,
            gate,
            provenance: BankProvenance::default(),
            rows: HashMap::new(),
            symbol_index: HashMap::new(),
            value_proj_delta: None,
        }
    }

    /// Insert or accumulate a sparse N-gram row delta. Returns `true` if the row already existed
    /// (a hash collision or incremental accumulation on an existing row).
    pub fn insert_row(&mut self, row_id: u32, delta: &[f32]) -> Result<bool> {
        if delta.len() != self.head_width {
            bail!(
                "MemoryBank::insert_row width {} != bank head_width {}",
                delta.len(),
                self.head_width
            );
        }
        let existed = if let Some(prev) = self.rows.get(&row_id) {
            let mut merged = prev.decode();
            for (m, &d) in merged.iter_mut().zip(delta) {
                *m += d;
            }
            self.rows
                .insert(row_id, QuantizedDeltaRow::encode(&merged, self.quant));
            self.provenance.collision_count += 1;
            true
        } else {
            self.rows
                .insert(row_id, QuantizedDeltaRow::encode(delta, self.quant));
            false
        };
        Ok(existed)
    }

    pub fn estimated_bytes(&self) -> usize {
        self.rows
            .values()
            .map(QuantizedDeltaRow::byte_len)
            .sum::<usize>()
            + self
                .value_proj_delta
                .as_ref()
                .map_or(0, |lr| (lr.u.len() + lr.v.len()) * 4)
    }

    /// Persist this bank to a versioned `.hmem` file (`HMEM` magic + u32 version + JSON payload).
    pub fn save_hmem(&self, path: &Path) -> Result<()> {
        let json = serde_json::to_vec(self).map_err(hanzo_ml::Error::wrap)?;
        let mut f = std::fs::File::create(path).map_err(hanzo_ml::Error::wrap)?;
        f.write_all(HMEM_MAGIC).map_err(hanzo_ml::Error::wrap)?;
        f.write_all(&HMEM_VERSION.to_le_bytes())
            .map_err(hanzo_ml::Error::wrap)?;
        f.write_all(&(json.len() as u64).to_le_bytes())
            .map_err(hanzo_ml::Error::wrap)?;
        f.write_all(&json).map_err(hanzo_ml::Error::wrap)?;
        Ok(())
    }

    /// Load a `.hmem` bank file from disk.
    pub fn load_hmem(path: &Path) -> Result<Self> {
        let mut f = std::fs::File::open(path).map_err(hanzo_ml::Error::wrap)?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(hanzo_ml::Error::wrap)?;
        if &magic != HMEM_MAGIC {
            bail!(
                "{} is not a valid .hmem file (magic={magic:?})",
                path.display()
            );
        }
        let mut ver = [0u8; 4];
        f.read_exact(&mut ver).map_err(hanzo_ml::Error::wrap)?;
        let version = u32::from_le_bytes(ver);
        if version != HMEM_VERSION {
            bail!("unsupported .hmem version {version} (expected {HMEM_VERSION})");
        }
        let mut len_b = [0u8; 8];
        f.read_exact(&mut len_b).map_err(hanzo_ml::Error::wrap)?;
        let len = u64::from_le_bytes(len_b) as usize;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf).map_err(hanzo_ml::Error::wrap)?;
        let bank: Self = serde_json::from_slice(&buf).map_err(hanzo_ml::Error::wrap)?;
        Ok(bank)
    }
}

/// Summary metadata for observability and receipts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OverlayStats {
    pub mvcc_rev: u32,
    pub mounted_banks: usize,
    pub total_sparse_rows: usize,
    pub total_bytes: usize,
    pub namespaces: Vec<String>,
    pub bank_ids: Vec<String>,
}

struct OverlayInner {
    banks: Vec<Arc<MemoryBank>>,
    /// MVCC history snapshots (`rev -> mounted bank list`) enabling exact rollback.
    history: HashMap<u32, Vec<Arc<MemoryBank>>>,
    /// Optional MoDE top-k active bank cap (`None` = evaluate all mounted banks).
    top_k_banks: Option<usize>,
}

/// Thread-safe MVCC `SparseMemoryOverlay` mounted alongside an immutable Qwen4/Zen7 PLE table.
///
/// When `active_count == 0`, the hot inference path performs only a single relaxed atomic load
/// (`is_active() == false`) and takes zero locks or allocations.
pub struct SparseMemoryOverlay {
    rev: AtomicU32,
    active_count: AtomicU32,
    inner: RwLock<OverlayInner>,
}

impl Default for SparseMemoryOverlay {
    fn default() -> Self {
        Self::new()
    }
}

impl SparseMemoryOverlay {
    pub fn new() -> Self {
        let mut history = HashMap::new();
        history.insert(0, Vec::new());
        Self {
            rev: AtomicU32::new(0),
            active_count: AtomicU32::new(0),
            inner: RwLock::new(OverlayInner {
                banks: Vec::new(),
                history,
                top_k_banks: None,
            }),
        }
    }

    /// Lock-free fast-path check for the token decode loop.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.active_count.load(Ordering::Relaxed) > 0
    }

    /// Current monotone MVCC revision (`0` = pure immutable Qwen4 foundation).
    #[inline]
    pub fn rev(&self) -> u32 {
        self.rev.load(Ordering::Acquire)
    }

    pub fn set_top_k_banks(&self, top_k: Option<usize>) {
        if let Ok(mut g) = self.inner.write() {
            g.top_k_banks = top_k;
        }
    }

    /// Mount (or atomically replace by `bank_id`) a memory bank and bump MVCC revision.
    pub fn mount(&self, bank: MemoryBank) -> Result<u32> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        g.banks.retain(|b| b.bank_id != bank.bank_id);
        g.banks.push(Arc::new(bank));
        let next_rev = self.rev.fetch_add(1, Ordering::AcqRel) + 1;
        let snap = g.banks.clone();
        g.history.insert(next_rev, snap);
        self.active_count
            .store(g.banks.len() as u32, Ordering::Release);
        Ok(next_rev)
    }

    /// Unmount a bank by `bank_id`. Returns `Some(new_rev)` if removed, `None` if not present.
    pub fn unmount(&self, bank_id: &str) -> Result<Option<u32>> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let before = g.banks.len();
        g.banks.retain(|b| b.bank_id != bank_id);
        if g.banks.len() == before {
            return Ok(None);
        }
        let next_rev = self.rev.fetch_add(1, Ordering::AcqRel) + 1;
        let snap = g.banks.clone();
        g.history.insert(next_rev, snap);
        self.active_count
            .store(g.banks.len() as u32, Ordering::Release);
        Ok(Some(next_rev))
    }

    /// Unmount every bank belonging to `namespace` (strict namespace isolation).
    pub fn unmount_namespace(&self, namespace: &str) -> Result<u32> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        g.banks.retain(|b| b.namespace != namespace);
        let next_rev = self.rev.fetch_add(1, Ordering::AcqRel) + 1;
        let snap = g.banks.clone();
        g.history.insert(next_rev, snap);
        self.active_count
            .store(g.banks.len() as u32, Ordering::Release);
        Ok(next_rev)
    }

    /// Roll back mounted banks to an exact prior MVCC revision (including `0` for pure base model),
    /// assigning a new monotone revision stamp so hybrid prefix caches stay isolated.
    pub fn rollback_to(&self, target_rev: u32) -> Result<u32> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let Some(snapshot) = g.history.get(&target_rev).cloned() else {
            bail!("SparseMemoryOverlay::rollback_to: unknown MVCC rev {target_rev}");
        };
        g.banks = snapshot.clone();
        let next_rev = self.rev.fetch_add(1, Ordering::AcqRel) + 1;
        g.history.insert(next_rev, snapshot);
        self.active_count
            .store(g.banks.len() as u32, Ordering::Release);
        Ok(next_rev)
    }

    pub fn stats(&self) -> Result<OverlayStats> {
        let g = self
            .inner
            .read()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        let mut ns = HashSet::new();
        let mut bank_ids = Vec::with_capacity(g.banks.len());
        let mut total_rows = 0usize;
        let mut total_bytes = 0usize;
        for b in &g.banks {
            ns.insert(b.namespace.clone());
            bank_ids.push(b.bank_id.clone());
            total_rows += b.rows.len();
            total_bytes += b.estimated_bytes();
        }
        let mut namespaces: Vec<String> = ns.into_iter().collect();
        namespaces.sort();
        Ok(OverlayStats {
            mvcc_rev: self.rev(),
            mounted_banks: g.banks.len(),
            total_sparse_rows: total_rows,
            total_bytes,
            namespaces,
            bank_ids,
        })
    }

    /// Evaluate `Σ_{j} g_j(h, k) ΔE_j(k)` over `rows` (`batch * seq * num_heads` row IDs), returning
    /// `Ok(None)` if no mounted bank matches any row in this chunk (zero device transfer!).
    ///
    /// When `h_mean` is `None`, constant banks use `gain` and contextual banks evaluate their bias;
    /// when `h_mean` is `Some([batch * seq, hidden])`, contextual banks evaluate their MoDE gate
    /// per token and respect `top_k_banks`.
    pub fn eval_row_deltas(
        &self,
        rows: &[u32],
        num_heads: usize,
        head_width: usize,
        batch: usize,
        seq: usize,
        h_mean: Option<&[f32]>,
        hidden: usize,
        dev: &Device,
    ) -> Result<Option<Tensor>> {
        if !self.is_active() || rows.is_empty() {
            return Ok(None);
        }
        let g = self
            .inner
            .read()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        if g.banks.is_empty() {
            return Ok(None);
        }
        let tokens = batch * seq;
        if rows.len() != tokens * num_heads {
            bail!(
                "eval_row_deltas rows len {} != {batch}*{seq}*{num_heads}",
                rows.len()
            );
        }
        let token_width = num_heads * head_width;
        let mut delta_buf: Option<Vec<f32>> = None;

        for t in 0..tokens {
            let h_slice = h_mean.and_then(|h| {
                let start = t * hidden;
                h.get(start..start + hidden)
            });
            // Compute MoDE gate per bank for token t
            let mut scored: Vec<(usize, f32)> = g
                .banks
                .iter()
                .enumerate()
                .filter(|(_, b)| b.head_width == head_width)
                .map(|(idx, b)| (idx, b.gate.evaluate(h_slice)))
                .filter(|(_, w)| w.abs() > 1e-7)
                .collect();
            if let Some(k) = g.top_k_banks {
                if scored.len() > k {
                    scored.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
                    scored.truncate(k);
                }
            }
            let row_base = t * num_heads;
            for (bank_idx, gain) in scored {
                let bank = &g.banks[bank_idx];
                for head in 0..num_heads {
                    let row_id = rows[row_base + head];
                    if let Some(qrow) = bank.rows.get(&row_id) {
                        let buf =
                            delta_buf.get_or_insert_with(|| vec![0.0f32; tokens * token_width]);
                        let dst_off = t * token_width + head * head_width;
                        qrow.accumulate_into(&mut buf[dst_off..dst_off + head_width], gain);
                    }
                }
            }
        }

        let Some(buf) = delta_buf else {
            return Ok(None);
        };
        let t = Tensor::from_vec(buf, (batch, seq, token_width), &Device::Cpu)?.to_device(dev)?;
        Ok(Some(t))
    }

    /// Evaluate optional reversible low-rank EngramEdit deltas `Σ_j g_j(h) (U_j V_j^T) e` on
    /// `ple_value` (returns `Ok(None)` when no mounted bank carries a `value_proj_delta`).
    pub fn eval_value_proj_delta(
        &self,
        e: &Tensor,
        h_mean: Option<&[f32]>,
        hidden: usize,
    ) -> Result<Option<Tensor>> {
        if !self.is_active() {
            return Ok(None);
        }
        let g = self
            .inner
            .read()
            .map_err(|_| hanzo_ml::Error::msg("SparseMemoryOverlay lock poisoned"))?;
        if !g.banks.iter().any(|b| b.value_proj_delta.is_some()) {
            return Ok(None);
        }
        let (b, s, e_dim) = e.dims3()?;
        let e_host: Vec<f32> = e
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let tokens = b * s;
        let mut out = vec![0.0f32; tokens * hidden];
        let mut touched = false;
        for t in 0..tokens {
            let h_slice = h_mean.and_then(|h| h.get(t * hidden..(t + 1) * hidden));
            let e_tok = &e_host[t * e_dim..(t + 1) * e_dim];
            let out_tok = &mut out[t * hidden..(t + 1) * hidden];
            for bank in &g.banks {
                if let Some(ref lr) = bank.value_proj_delta {
                    if lr.d_in == e_dim && lr.d_out == hidden {
                        let gain = bank.gate.evaluate(h_slice);
                        if gain.abs() > 1e-7 {
                            lr.add_matvec(e_tok, gain, out_tok);
                            touched = true;
                        }
                    }
                }
            }
        }
        if !touched {
            return Ok(None);
        }
        let delta = Tensor::from_vec(out, (b, s, hidden), &Device::Cpu)?
            .to_device(e.device())?
            .to_dtype(e.dtype())?;
        Ok(Some(delta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_quant_f32_int8_int4_roundtrip_and_compression() {
        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.05).collect();
        let r32 = QuantizedDeltaRow::encode(&src, RowQuant::F32);
        let r8 = QuantizedDeltaRow::encode(&src, RowQuant::Int8);
        let r4 = QuantizedDeltaRow::encode(&src, RowQuant::Int4);
        assert_eq!(r32.decode(), src);
        let err8 = r8
            .decode()
            .iter()
            .zip(&src)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err4 = r4
            .decode()
            .iter()
            .zip(&src)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err8 < 0.02, "Int8 max err {err8}");
        assert!(err4 < 0.25, "Int4 max err {err4}");
        assert!(r4.payload.len() == 32 && r8.payload.len() == 64 && r32.payload.len() == 256);
    }

    #[test]
    fn overlay_mvcc_mount_unmount_namespace_rollback_and_mode_gating() -> Result<()> {
        let overlay = SparseMemoryOverlay::new();
        assert!(!overlay.is_active());
        assert_eq!(overlay.rev(), 0);

        let mut b1 = MemoryBank::new(
            "hanzo-core",
            "org/hanzo",
            4,
            RowQuant::Int8,
            MoDEGate::Contextual {
                router_key: vec![1.0, 0.0, 0.0, 0.0],
                temperature: 0.1,
                bias: 0.0,
                gain: 1.0,
            },
        );
        b1.insert_row(10, &[1.0, -1.0, 0.5, 0.25])?;

        let mut b2 = MemoryBank::new(
            "lux-consensus",
            "org/lux",
            4,
            RowQuant::F32,
            MoDEGate::Contextual {
                router_key: vec![0.0, 1.0, 0.0, 0.0],
                temperature: 0.1,
                bias: 0.0,
                gain: 1.0,
            },
        );
        b2.insert_row(10, &[0.0, 2.0, 0.0, -0.5])?;

        let rev1 = overlay.mount(b1.clone())?;
        let rev2 = overlay.mount(b2)?;
        assert_eq!(rev1, 1);
        assert_eq!(rev2, 2);
        assert!(overlay.is_active());

        // Top-1 MoDE routing selects hanzo-core when h points along e_0
        overlay.set_top_k_banks(Some(1));
        let h_hanzo = [1.0f32, 0.0, 0.0, 0.0];
        let d_hanzo = overlay
            .eval_row_deltas(&[10, 99], 2, 4, 1, 1, Some(&h_hanzo), 4, &Device::Cpu)?
            .expect("should match row 10");
        let v_hanzo: Vec<f32> = d_hanzo.flatten_all()?.to_vec1()?;
        assert!(
            v_hanzo[0] > 0.9 && v_hanzo[1] < -0.9,
            "hanzo bank selected: {v_hanzo:?}"
        );
        assert_eq!(&v_hanzo[4..8], &[0.0; 4]);

        // Top-1 MoDE routing switches to lux-consensus when h points along e_1
        let h_lux = [0.0f32, 1.0, 0.0, 0.0];
        let d_lux = overlay
            .eval_row_deltas(&[10, 99], 2, 4, 1, 1, Some(&h_lux), 4, &Device::Cpu)?
            .expect("should match row 10");
        let v_lux: Vec<f32> = d_lux.flatten_all()?.to_vec1()?;
        assert!(
            v_lux[0].abs() < 1e-5 && v_lux[1] > 1.9,
            "lux bank selected: {v_lux:?}"
        );

        // Namespace isolation removes only org/lux
        let rev3 = overlay.unmount_namespace("org/lux")?;
        assert_eq!(rev3, 3);
        assert_eq!(overlay.stats()?.bank_ids, vec!["hanzo-core"]);

        // Exact rollback to rev 0 restores pure immutable foundation (is_active == false)
        let rev4 = overlay.rollback_to(0)?;
        assert_eq!(rev4, 4);
        assert!(!overlay.is_active());
        assert!(overlay
            .eval_row_deltas(&[10, 99], 2, 4, 1, 1, Some(&h_hanzo), 4, &Device::Cpu)?
            .is_none());

        // .hmem file persistence roundtrip
        let tmp = std::env::temp_dir().join("zen7_test_bank.hmem");
        b1.save_hmem(&tmp)?;
        let loaded = MemoryBank::load_hmem(&tmp)?;
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.bank_id, "hanzo-core");
        assert_eq!(loaded.rows.len(), 1);
        assert_eq!(loaded.rows[&10], b1.rows[&10]);
        Ok(())
    }

    #[test]
    fn hmem_compiler_wire_format_interoperability() -> Result<()> {
        // Verify exact JSON schema produced by `scripts/zen7_memory_compiler.py`
        let json_payload = r#"{"bank_id":"hanzo-ecosystem-wire","namespace":"org/hanzo-ecosystem","version":1,"head_width":4,"quant":"Int8","gate":{"Constant":{"gain":1.0}},"provenance":{"source_repo":"hanzo+lux+zoo+zen","git_commit":"test","created_at_utc":"2026-12-11T00:00:00Z","compiler_version":"zen7-memory-compiler/0.1.0","entry_count":1,"collision_count":0,"notes":"wire test"},"rows":{"42":{"quant":"Int8","width":4,"scale":0.01,"payload":[10,246,20,236]}},"symbol_index":{"hanzo/engine::SparseMemoryOverlay":"hanzo/engine:hanzo-engine/src/memory/mod.rs#L1"},"value_proj_delta":null}"#;
        let tmp = std::env::temp_dir().join("zen7_wire_compat.hmem");
        {
            let mut f = std::fs::File::create(&tmp).map_err(hanzo_ml::Error::wrap)?;
            f.write_all(HMEM_MAGIC).map_err(hanzo_ml::Error::wrap)?;
            f.write_all(&HMEM_VERSION.to_le_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
            f.write_all(&(json_payload.len() as u64).to_le_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
            f.write_all(json_payload.as_bytes())
                .map_err(hanzo_ml::Error::wrap)?;
        }
        let bank = MemoryBank::load_hmem(&tmp)?;
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(bank.bank_id, "hanzo-ecosystem-wire");
        assert_eq!(bank.rows.len(), 1);
        let decoded = bank.rows[&42].decode();
        assert!((decoded[0] - 0.10).abs() < 1e-5);
        assert!((decoded[1] + 0.10).abs() < 1e-5);
        assert!((decoded[2] - 0.20).abs() < 1e-5);
        assert!((decoded[3] + 0.20).abs() < 1e-5);

        // If the compiler already emitted `/tmp/zen7_hanzo_ecosystem_1000.hmem`, verify full real load!
        let real_hmem = std::path::Path::new("/tmp/zen7_hanzo_ecosystem_1000.hmem");
        if real_hmem.exists() {
            let real_bank = MemoryBank::load_hmem(real_hmem)?;
            assert_eq!(real_bank.head_width, 128);
            assert!(
                real_bank.rows.len() > 10_000,
                "rows={}",
                real_bank.rows.len()
            );
            assert_eq!(real_bank.symbol_index.len(), 1000);
        }
        Ok(())
    }
}
