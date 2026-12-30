//! Disk-spill prefix framing: `CacheElement <-> bytes`, plus spill/restore glue.

use hanzo_ml::{Device, Result};

use crate::{
    disk_kv_cache::{key_for_bytes, KvcHeader, SaveReason},
    kv_cache::{ByteReader, RecurrentStateSnapshot, RestoreLimits},
    pipeline::KvCache,
};

use super::{CacheElement, DiskSpill};

// Version 1 stored only the shape. Never restore a prefix that cannot identify
// the checkpoint and the loading settings which produced it.
const PREFIX_PAYLOAD_VERSION: u8 = 2;

pub(super) fn prefix_header(fingerprint: u64, identity: &[u8; 32]) -> [u8; 41] {
    let mut bytes = [0; 41];
    bytes[0] = PREFIX_PAYLOAD_VERSION;
    bytes[1..9].copy_from_slice(&fingerprint.to_le_bytes());
    bytes[9..].copy_from_slice(identity);
    bytes
}

fn checked_payload<'a>(bytes: &'a [u8], fingerprint: u64, identity: &[u8; 32]) -> Option<&'a [u8]> {
    bytes.strip_prefix(prefix_header(fingerprint, identity).as_slice())
}

impl CacheElement {
    /// Serialize a whole prefix — every layer in order, recurrent-state snapshots,
    /// and modality hashes — into a self-describing byte buffer for the disk spill
    /// store. Each layer reuses [`KvCache::to_payload`]; GPU tensors are copied to
    /// host as part of that per-layer safetensors encode. This is the inverse of
    /// [`Self::from_bytes`].
    pub(super) fn to_bytes(&self, fingerprint: u64, identity: &[u8; 32]) -> Result<Vec<u8>> {
        let mut out = prefix_header(fingerprint, identity).to_vec();

        out.extend_from_slice(&(self.cache.len() as u32).to_le_bytes());
        for layer in &self.cache {
            match layer {
                Some(kv) => {
                    out.push(1u8);
                    let payload = kv.to_payload()?;
                    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
                    out.extend_from_slice(&payload);
                }
                None => out.push(0u8),
            }
        }

        match &self.recurrent_snapshots {
            Some(snaps) => {
                out.push(1u8);
                out.extend_from_slice(&(snaps.len() as u32).to_le_bytes());
                for snap in snaps {
                    write_recurrent_snapshot(&mut out, snap)?;
                }
            }
            None => out.push(0u8),
        }

        write_hashes(&mut out, self.image_hashes.as_deref());
        write_hashes(&mut out, self.audio_hashes.as_deref());
        write_hashes(&mut out, self.video_hashes.as_deref());

        Ok(out)
    }

    /// Reconstruct a prefix from [`Self::to_bytes`], materializing every tensor on
    /// `device`. A trust boundary: the model fingerprint must match `limits`, every
    /// count/dimension is bounded by `limits` before any allocation, and
    /// malformed/truncated/foreign input returns an error rather than panicking or
    /// over-allocating.
    pub(super) fn from_bytes(
        bytes: &[u8],
        device: &Device,
        limits: &RestoreLimits,
        identity: &[u8; 32],
    ) -> Result<Self> {
        let Some(payload) = checked_payload(bytes, limits.fingerprint, identity) else {
            hanzo_ml::bail!("prefix payload: version, shape or measured model mismatch");
        };
        let mut r = ByteReader::new(payload);

        let n_layers = usize_from_u64(u64::from(r.read_u32()?))?;
        if n_layers > limits.max_layers {
            hanzo_ml::bail!(
                "prefix payload: n_layers {n_layers} exceeds model layers {}",
                limits.max_layers
            );
        }
        let mut cache = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            match r.read_u8()? {
                0 => cache.push(None),
                1 => {
                    let len = usize_from_u64(r.read_u64()?)?;
                    if len as u64 > limits.max_payload_bytes {
                        hanzo_ml::bail!(
                            "prefix payload: layer length {len} exceeds budget {}",
                            limits.max_payload_bytes
                        );
                    }
                    let payload = r.read_bytes(len)?;
                    cache.push(Some(KvCache::from_payload(payload, device, limits)?));
                }
                other => hanzo_ml::bail!("prefix payload: bad layer flag {other}"),
            }
        }

        let recurrent_snapshots = match r.read_u8()? {
            0 => None,
            1 => {
                let n = usize_from_u64(u64::from(r.read_u32()?))?;
                if n > limits.max_layers {
                    hanzo_ml::bail!(
                        "prefix payload: recurrent count {n} exceeds model layers {}",
                        limits.max_layers
                    );
                }
                let mut snaps = Vec::with_capacity(n);
                for _ in 0..n {
                    snaps.push(read_recurrent_snapshot(&mut r, device, limits)?);
                }
                Some(snaps)
            }
            other => hanzo_ml::bail!("prefix payload: bad recurrent flag {other}"),
        };

        let image_hashes = read_hashes(&mut r, limits)?;
        let audio_hashes = read_hashes(&mut r, limits)?;
        let video_hashes = read_hashes(&mut r, limits)?;

        Ok(Self {
            cache,
            recurrent_snapshots,
            recurrent_checkpoints: Vec::new(),
            image_hashes,
            audio_hashes,
            video_hashes,
        })
    }
}

fn write_recurrent_snapshot(out: &mut Vec<u8>, snap: &RecurrentStateSnapshot) -> Result<()> {
    if snap.is_empty() {
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        return Ok(());
    }
    let conv = snap.conv_state.contiguous()?;
    let recurrent = snap.recurrent_state.contiguous()?;
    let blob = safetensors::serialize(
        [
            ("conv".to_string(), &conv),
            ("recurrent".to_string(), &recurrent),
        ],
        None,
    )
    .map_err(|e| hanzo_ml::Error::Msg(format!("prefix payload: recurrent encode failed: {e}")))?;
    out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
    out.extend_from_slice(&blob);
    out.extend_from_slice(&(snap.seqlen_offset as u64).to_le_bytes());
    Ok(())
}

fn read_recurrent_snapshot(
    r: &mut ByteReader<'_>,
    device: &Device,
    limits: &RestoreLimits,
) -> Result<RecurrentStateSnapshot> {
    let blob_len = usize_from_u64(r.read_u64()?)?;
    if blob_len == 0 {
        let seqlen_offset = usize_from_u64(r.read_u64()?)?;
        if seqlen_offset != 0 {
            hanzo_ml::bail!(
                "prefix payload: empty recurrent blob has non-zero offset {seqlen_offset}"
            );
        }
        return RecurrentStateSnapshot::empty(hanzo_ml::DType::BF16, hanzo_ml::DType::F32);
    }
    if blob_len as u64 > limits.max_payload_bytes {
        hanzo_ml::bail!(
            "prefix payload: recurrent blob_len {blob_len} exceeds budget {}",
            limits.max_payload_bytes
        );
    }
    let blob = r.read_bytes(blob_len)?;
    let mut map = hanzo_ml::safetensors::load_buffer(blob, device)?;
    let conv_state = map
        .remove("conv")
        .ok_or_else(|| hanzo_ml::Error::Msg("prefix payload: missing conv state".into()))?;
    let recurrent_state = map
        .remove("recurrent")
        .ok_or_else(|| hanzo_ml::Error::Msg("prefix payload: missing recurrent state".into()))?;
    let seqlen_offset = usize_from_u64(r.read_u64()?)?;
    Ok(RecurrentStateSnapshot {
        conv_state,
        recurrent_state,
        seqlen_offset,
    })
}

fn write_hashes(out: &mut Vec<u8>, hashes: Option<&[u64]>) {
    match hashes {
        Some(h) => {
            out.push(1u8);
            out.extend_from_slice(&(h.len() as u32).to_le_bytes());
            for &x in h {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        None => out.push(0u8),
    }
}

fn read_hashes(r: &mut ByteReader<'_>, limits: &RestoreLimits) -> Result<Option<Vec<u64>>> {
    match r.read_u8()? {
        0 => Ok(None),
        1 => {
            let n = usize_from_u64(u64::from(r.read_u32()?))?;
            if n > limits.max_seq_len {
                hanzo_ml::bail!(
                    "prefix payload: hash count {n} exceeds model max context {}",
                    limits.max_seq_len
                );
            }
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(r.read_u64()?);
            }
            Ok(Some(v))
        }
        other => hanzo_ml::bail!("prefix payload: bad hash flag {other}"),
    }
}

fn usize_from_u64(v: u64) -> Result<usize> {
    usize::try_from(v)
        .map_err(|_| hanzo_ml::Error::Msg("prefix payload: length exceeds usize".into()))
}

pub(super) fn tokens_to_le_bytes(toks: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(toks.len() * 4);
    for &t in toks {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out
}

pub(super) fn tokens_from_le_bytes(bytes: &[u8]) -> Option<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect(),
    )
}

pub(super) fn spill_prefix(spill: &DiskSpill, toks: &[u32], element: &CacheElement) -> Result<()> {
    let payload = element.to_bytes(spill.limits.fingerprint, &spill.binding.identity)?;
    let token_bytes = tokens_to_le_bytes(toks);
    let key = key_for_bytes(&token_bytes);
    let header = KvcHeader::new(
        0,
        SaveReason::Evict,
        u32::try_from(toks.len()).unwrap_or(u32::MAX),
        0,
    );
    // Encoding the layers can take time. Do not publish after a load change.
    if !spill.binding.current() {
        return Ok(());
    }
    spill
        .store
        .save(&key, header, &token_bytes, &payload)
        .map_err(|e| hanzo_ml::Error::Msg(format!("kv spill save failed: {e}")))
}
