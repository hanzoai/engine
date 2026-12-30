//! Gemma 4 text as Core ML programs: one that makes the per-layer embeddings and one per group
//! of five layers, each group ending in its full-attention layer.
//!
//! The weights are the checkpoint's own 2, 4 and 8 bit integers times their scales, held as
//! float16 in the program. Every projection's input and output are rounded to the checkpoint's
//! 8 bit activation scales, as its reference implementation does, and the keys and values to
//! their 8 bit cache scales. The model was trained with that rounding and is not the same
//! model without it.

use std::ops::Range;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde_json::Value;

use crate::mil::{Program, V};
use crate::net::halves;
use crate::weights::Weights;

const TEXT: &str = "model.language_model.";
/// Layers in one program.
const GROUP: usize = 5;

/// The past positions a layer attends to, and where its kept keys and values sit.
#[derive(Debug, Clone, Copy)]
pub enum Span {
    /// Every one: position `p` is in slot `p` of these many.
    All(usize),
    /// The last ones: these many slots, the newest position in the last.
    Recent(usize),
}

impl Span {
    pub fn slots(self) -> usize {
        match self {
            Span::All(slots) | Span::Recent(slots) => slots,
        }
    }

    /// Whether row `t` of a chunk that follows `at` kept positions attends to `slot`.
    pub fn sees(self, slot: usize, t: usize, at: usize) -> bool {
        match self {
            Span::All(_) => slot < at,
            // The slot holds position `at + slot - slots`: it must exist, and be among the
            // `slots` before the row's own, `at + t`.
            Span::Recent(slots) => slot + at >= slots && slot >= t,
        }
    }

    /// Keep `new`, the rows of the positions from `at` on, in `memory`, a row of `width`
    /// values a slot.
    pub fn keep<T: Copy>(self, memory: &mut [T], new: &[T], width: usize, at: usize) {
        match self {
            Span::All(_) => memory[at * width..][..new.len()].copy_from_slice(new),
            Span::Recent(_) => {
                memory.copy_within(new.len().., 0);
                let from = memory.len() - new.len();
                memory[from..].copy_from_slice(new);
            }
        }
    }
}

/// The sizes that fix the graph.
#[derive(Debug, Clone)]
pub struct Gemma {
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    /// Head width of the sliding-window layers and of the full-attention ones.
    pub narrow: usize,
    pub wide: usize,
    /// Width of one layer's share of the per-layer embedding.
    pub per_layer: usize,
    pub window: usize,
    /// Whether each layer attends to the whole sequence.
    pub full: Vec<bool>,
    /// From this layer on, keys and values are those of an earlier layer.
    pub shared: usize,
    pub vocab: usize,
    pub eps: f32,
    pub softcap: f32,
    pub narrow_theta: f64,
    pub wide_theta: f64,
    /// Share of a wide head that rotary positions turn.
    pub wide_rotary: f64,
    /// Positions one call computes.
    pub chunk: usize,
    /// Positions the key/value memory holds.
    pub context: usize,
}

impl Gemma {
    /// Read a `config.json`, refusing anything these programs do not express.
    pub fn read(model: &Path, chunk: usize, context: usize) -> Result<Self> {
        let config: Value = serde_json::from_slice(&std::fs::read(model.join("config.json"))?)?;
        let text = &config["text_config"];
        if text["model_type"] != "gemma4_text" || text["enable_moe_block"] == true {
            bail!("these programs are for dense gemma4_text models");
        }
        let n = |key: &str| {
            text[key]
                .as_u64()
                .map(|v| v as usize)
                .with_context(|| format!("config.json has no text_config.{key}"))
        };
        let f = |v: &Value, key: &str| {
            v[key]
                .as_f64()
                .with_context(|| format!("config.json has no {key}"))
        };
        let full: Vec<bool> = text["layer_types"]
            .as_array()
            .context("config.json has no layer_types")?
            .iter()
            .map(|t| t == "full_attention")
            .collect();
        let rope = &text["rope_parameters"];
        if n("num_key_value_heads")? != 1 {
            bail!("these programs take one key/value head");
        }
        let gemma = Self {
            hidden: n("hidden_size")?,
            intermediate: n("intermediate_size")?,
            heads: n("num_attention_heads")?,
            narrow: n("head_dim")?,
            wide: n("global_head_dim")?,
            per_layer: n("hidden_size_per_layer_input")?,
            window: n("sliding_window")?,
            shared: full.len() - n("num_kv_shared_layers")?,
            full,
            vocab: n("vocab_size")?,
            eps: text["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            softcap: f(text, "final_logit_softcapping")? as f32,
            narrow_theta: f(&rope["sliding_attention"], "rope_theta")?,
            wide_theta: f(&rope["full_attention"], "rope_theta")?,
            wide_rotary: f(&rope["full_attention"], "partial_rotary_factor")?,
            chunk,
            context,
        };
        if context < 2 * chunk || chunk >= gemma.window {
            bail!("unsupported chunk {chunk} and context {context}");
        }
        Ok(gemma)
    }

    pub fn layers(&self) -> usize {
        self.full.len()
    }

    /// The span of a full-attention layer, or of a sliding one, which sees `window` positions
    /// that end with its own and so keeps one fewer.
    pub fn span(&self, full: bool) -> Span {
        if full {
            Span::All(self.context)
        } else {
            Span::Recent(self.window - 1)
        }
    }

    /// The layer whose keys and values `layer` attends to.
    pub fn source(&self, layer: usize) -> usize {
        if layer < self.shared {
            return layer;
        }
        (0..self.shared)
            .rev()
            .find(|&i| self.full[i] == self.full[layer])
            .unwrap_or(layer)
    }

    pub fn head(&self, layer: usize) -> usize {
        if self.full[layer] {
            self.wide
        } else {
            self.narrow
        }
    }

    pub fn parts(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        (0..self.layers())
            .step_by(GROUP)
            .map(|from| from..self.layers().min(from + GROUP))
    }

    /// Rotary frequencies for the first half of a head; the rest of a wide head does not turn.
    pub fn frequencies(&self, full: bool) -> Vec<f64> {
        let (dim, theta, share) = if full {
            (self.wide, self.wide_theta, self.wide_rotary)
        } else {
            (self.narrow, self.narrow_theta, 1.0)
        };
        let turned = (share * dim as f64 / 2.0) as usize;
        (0..dim / 2)
            .map(|i| {
                if i < turned {
                    theta.powf(-(2.0 * i as f64) / dim as f64)
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// Integer `i` of a packed row: 2 and 4 bit values are stored offset to be unsigned, the low
/// bits first; 8 bit values are signed bytes.
fn integer(row: &[u8], i: usize, bits: usize) -> i32 {
    match bits {
        2 => i32::from((row[i / 4] >> (2 * (i % 4))) & 3) - 2,
        4 => i32::from((row[i / 2] >> (4 * (i % 2))) & 15) - 8,
        _ => i32::from(row[i] as i8),
    }
}

/// A packed table: `rows` of `width` integers, each row with its own scales. The scales are
/// read once; the integers stay in the checkpoint.
pub struct Packed {
    table: String,
    pub rows: usize,
    pub width: usize,
    bits: usize,
    bytes: usize,
    scales: Vec<f32>,
    groups: usize,
}

impl Packed {
    pub fn open(w: &Weights, table: String, scale: &str, width: usize) -> Result<Self> {
        let (shape, data) = w.raw(&table)?;
        let [rows, bytes] = shape[..] else {
            bail!("{table} is not a matrix");
        };
        let bits = bytes * 8 / width;
        if ![2, 4, 8].contains(&bits) || bytes != width * bits / 8 || data.len() != rows * bytes {
            bail!("{table} does not hold {width} packed integers a row");
        }
        let (shape, scales) = w.float(scale)?;
        let groups = shape.get(1).copied().unwrap_or(1);
        if scales.len() != rows * groups || width % groups != 0 {
            bail!("{scale} does not match {table}");
        }
        Ok(Self {
            table,
            rows,
            width,
            bits,
            bytes,
            scales,
            groups,
        })
    }

    /// Append row `row` of `w` in float32.
    pub fn row(&self, w: &Weights, row: usize, out: &mut Vec<f32>) -> Result<()> {
        if row >= self.rows {
            bail!("row {row} of {}, which has {}", self.table, self.rows);
        }
        let data = &w.raw(&self.table)?.1[row * self.bytes..(row + 1) * self.bytes];
        let block = self.width / self.groups;
        let scales = &self.scales[row * self.groups..(row + 1) * self.groups];
        out.extend((0..self.width).map(|i| integer(data, i, self.bits) as f32 * scales[i / block]));
        Ok(())
    }
}

/// The scalar tensor `name`.
pub fn scalar(w: &Weights, name: &str) -> Result<f32> {
    w.float(name)?
        .1
        .first()
        .copied()
        .with_context(|| format!("{name} is empty"))
}

/// `value` rounded to steps of `scale`, held to 8 bits. A scale of zero leaves it alone.
pub fn rounded(value: f32, scale: f32) -> f32 {
    if scale == 0.0 {
        value
    } else {
        (value / scale).round_ties_even().clamp(-128.0, 127.0) * scale
    }
}

/// One chunk's keys and values, `[1, 1, chunk, head]`.
type Made = (V, V);

struct Net<'a> {
    p: Program,
    w: &'a Weights,
    g: &'a Gemma,
}

impl Net<'_> {
    /// Vector `name` as a constant laid out as `shape`.
    fn load(&mut self, name: &str, shape: &[usize]) -> Result<V> {
        let (_, data) = self.w.float(&format!("{TEXT}{name}"))?;
        if data.len() != shape.iter().product::<usize>() {
            bail!("{name} has {} values, expected {shape:?}", data.len());
        }
        self.p.weight(shape, &halves(&data))
    }

    /// The norm weight `name` applied to the RMS norm of `x` along `axis`.
    fn norm(&mut self, x: &V, axis: usize, name: &str) -> Result<V> {
        let mut shape = vec![1; 4];
        shape[axis] = x.shape[axis];
        let weight = self.load(name, &shape)?;
        let scaled = self.p.rms(x, axis, self.g.eps)?;
        Ok(self.p.mul(&scaled, &weight))
    }

    fn rounding(&mut self, x: &V, scale: &str) -> Result<V> {
        let scale = scalar(self.w, &format!("{TEXT}{scale}"))?;
        if scale == 0.0 {
            return Ok(x.clone());
        }
        let up = self.p.scalar(scale.recip())?;
        let steps = self.p.mul(x, &up);
        let steps = self.p.round(&steps);
        let steps = self.p.clip(&steps, -128.0, 127.0)?;
        let down = self.p.scalar(scale)?;
        Ok(self.p.mul(&steps, &down))
    }

    /// The quantized projection `name` over the channel axis of `[1, C, 1, W]`.
    fn linear(&mut self, x: &V, name: &str, out: usize) -> Result<V> {
        let width = x.shape[1];
        let table = Packed::open(
            self.w,
            format!("{TEXT}{name}.weight"),
            &format!("{TEXT}{name}.weight_scale"),
            width,
        )?;
        if table.rows != out {
            bail!("{name} has {} rows, expected {out}", table.rows);
        }
        let mut values = Vec::with_capacity(out * width);
        for row in 0..out {
            table.row(self.w, row, &mut values)?;
        }
        let weight = self.p.weight(&[out, width, 1, 1], &halves(&values))?;
        let x = self.rounding(x, &format!("{name}.input_activation_scale"))?;
        let y = self.p.conv(&x, &weight, 1);
        self.rounding(&y, &format!("{name}.output_activation_scale"))
    }

    /// GELU by its tanh form. The cube is built one factor at a time, since the Neural Engine
    /// squares a tensor coarsely when both operands are the same one.
    fn gelu(&mut self, x: &V) -> Result<V> {
        let c = self.p.scalar(0.044_715)?;
        let cube = self.p.mul(x, &c);
        let cube = self.p.mul(&cube, x);
        let cube = self.p.mul(&cube, x);
        let inner = self.p.add(x, &cube);
        let c = self.p.scalar((2.0 / std::f32::consts::PI).sqrt())?;
        let inner = self.p.mul(&inner, &c);
        let inner = self.p.tanh(&inner);
        let one = self.p.scalar(1.0)?;
        let inner = self.p.add(&inner, &one);
        let half = self.p.scalar(0.5)?;
        let inner = self.p.mul(&inner, &half);
        Ok(self.p.mul(x, &inner))
    }

    fn rotate(&mut self, x: &V, cos: &V, sin: &V) -> Result<V> {
        let (d, half) = (x.shape[3], x.shape[3] / 2);
        let low = self.p.slice(x, 3, 0, half);
        let high = self.p.slice(x, 3, half, d);
        let minus = self.p.scalar(-1.0)?;
        let high = self.p.mul(&high, &minus);
        let turned = self.p.concat(&[high, low], 3);
        let straight = self.p.mul(x, cos);
        let crossed = self.p.mul(&turned, sin);
        Ok(self.p.add(&straight, &crossed))
    }

    /// `[1, heads * d, 1, C]` as `[1, heads, C, d]`.
    fn split(&mut self, x: &V, heads: usize, d: usize) -> V {
        let v = self.p.reshape(x, &[1, heads, d, self.g.chunk]);
        self.p.transpose(&v, &[0, 1, 3, 2])
    }
}

/// What a layer reads besides its input.
struct Positions {
    cos: V,
    sin: V,
    mask: V,
}

impl Net<'_> {
    /// Attention of layer `i` over the past `keys` and `values` followed by this chunk's `new`
    /// ones, which it makes itself when `new` is `None`.
    fn attention(
        &mut self,
        x: &V,
        i: usize,
        at: &Positions,
        past: (V, V),
        new: Option<Made>,
    ) -> Result<(V, Made)> {
        let g = self.g;
        let (c, n, d) = (g.chunk, g.heads, g.head(i));
        let len = past.0.shape[2];
        let base = format!("layers.{i}.self_attn");

        let q = self.linear(x, &format!("{base}.q_proj"), n * d)?;
        let q = self.split(&q, n, d);
        let q = self.norm(&q, 3, &format!("{base}.q_norm.weight"))?;
        let q = self.rotate(&q, &at.cos, &at.sin)?;
        let (k, v) = match new {
            Some(shared) => shared,
            None => {
                let k = self.linear(x, &format!("{base}.k_proj"), d)?;
                let k = self.split(&k, 1, d);
                let k = self.norm(&k, 3, &format!("{base}.k_norm.weight"))?;
                let k = self.rotate(&k, &at.cos, &at.sin)?;
                let k = self.rounding(&k, &format!("{base}.k_cache_scale"))?;
                let v = self.linear(x, &format!("{base}.v_proj"), d)?;
                let v = self.split(&v, 1, d);
                // The value norm has no weight.
                let v = self.p.rms(&v, 3, g.eps)?;
                let v = self.rounding(&v, &format!("{base}.v_cache_scale"))?;
                self.p.output(&format!("new_k{i}"), &k);
                self.p.output(&format!("new_v{i}"), &v);
                (k, v)
            }
        };
        let made = (k.clone(), v.clone());
        let keys = self.p.concat(&[past.0, k], 2);
        let values = self.p.concat(&[past.1, v], 2);
        let q = self.p.reshape(&q, &[1, 1, n * c, d]);
        let keys = self.p.transpose(&keys, &[0, 1, 3, 2]);
        let scores = self.p.matmul(&q, &keys);
        let scores = self.p.reshape(&scores, &[1, n, c, len + c]);
        let scores = self.p.add(&scores, &at.mask);
        let probs = self.p.softmax(&scores, 3);
        let probs = self.p.reshape(&probs, &[1, 1, n * c, len + c]);
        let y = self.p.matmul(&probs, &values);
        let y = self.p.reshape(&y, &[1, n, c, d]);
        let y = self.p.transpose(&y, &[0, 1, 3, 2]);
        let y = self.p.reshape(&y, &[1, n * d, 1, c]);
        let y = self.linear(&y, &format!("{base}.o_proj"), g.hidden)?;
        Ok((y, made))
    }

    /// Layer `i` over `h`, with its share `ple` of the per-layer embedding.
    fn layer(
        &mut self,
        h: &V,
        ple: &V,
        i: usize,
        at: &Positions,
        past: (V, V),
        new: Option<Made>,
    ) -> Result<(V, Made)> {
        let g = self.g;
        let layer = format!("layers.{i}");
        let x = self.norm(h, 1, &format!("{layer}.input_layernorm.weight"))?;
        let (x, made) = self.attention(&x, i, at, past, new)?;
        let x = self.norm(&x, 1, &format!("{layer}.post_attention_layernorm.weight"))?;
        let h = self.p.add(h, &x);

        let width = g.intermediate * if i < g.shared { 1 } else { 2 };
        let x = self.norm(&h, 1, &format!("{layer}.pre_feedforward_layernorm.weight"))?;
        let gate = self.linear(&x, &format!("{layer}.mlp.gate_proj"), width)?;
        let up = self.linear(&x, &format!("{layer}.mlp.up_proj"), width)?;
        let gate = self.gelu(&gate)?;
        let x = self.p.mul(&gate, &up);
        let x = self.linear(&x, &format!("{layer}.mlp.down_proj"), g.hidden)?;
        let x = self.norm(&x, 1, &format!("{layer}.post_feedforward_layernorm.weight"))?;
        let h = self.p.add(&h, &x);

        let x = self.linear(&h, &format!("{layer}.per_layer_input_gate"), g.per_layer)?;
        let x = self.gelu(&x)?;
        let x = self.p.mul(&x, ple);
        let x = self.linear(&x, &format!("{layer}.per_layer_projection"), g.hidden)?;
        let x = self.norm(&x, 1, &format!("{layer}.post_per_layer_input_norm.weight"))?;
        let h = self.p.add(&h, &x);
        let scale = self.load(&format!("{layer}.layer_scalar"), &[1, 1, 1, 1])?;
        Ok((self.p.mul(&h, &scale), made))
    }
}

/// Write the program that mixes the embeddings `x`, `[1, hidden, 1, chunk]`, into the token's
/// per-layer embedding `token`, giving `ple`, both `[1, layers * per_layer, 1, chunk]`.
pub fn write_ple(weights: &Weights, dir: &Path, g: &Gemma) -> Result<()> {
    let (c, width) = (g.chunk, g.layers() * g.per_layer);
    let mut p = Program::create(dir)?;
    let x = p.input("x", &[1, g.hidden, 1, c]);
    let token = p.input("token", &[1, width, 1, c]);
    let mut net = Net { p, w: weights, g };
    let project = net.load(
        "per_layer_model_projection.weight",
        &[width, g.hidden, 1, 1],
    )?;
    let y = net.p.conv(&x, &project, 1);
    let scale = net.p.scalar((g.hidden as f32).sqrt().recip())?;
    let y = net.p.mul(&y, &scale);
    let y = net.p.reshape(&y, &[1, g.layers(), g.per_layer, c]);
    let y = net.norm(&y, 2, "per_layer_projection_norm.weight")?;
    let y = net.p.reshape(&y, &[1, width, 1, c]);
    let y = net.p.add(&y, &token);
    let scale = net.p.scalar(std::f32::consts::FRAC_1_SQRT_2)?;
    let y = net.p.mul(&y, &scale);
    net.p.output("ple", &y);
    net.p.finish(dir)
}

/// Write `layers` of the model as a Core ML package in `dir`. Input `x` and output `hidden` are
/// `[1, hidden, 1, chunk]`, except that the last group normalizes and returns the one position
/// `pick` names, as `[1, 1, hidden, 1]`. A layer that shares keys and values reads its source's
/// past as `k{s}`/`v{s}` and, when the source is in an earlier group, this chunk's as
/// `sk{s}`/`sv{s}`.
pub fn write(weights: &Weights, dir: &Path, g: &Gemma, layers: Range<usize>) -> Result<()> {
    let c = g.chunk;
    let mut p = Program::create(dir)?;
    let x = p.input("x", &[1, g.hidden, 1, c]);
    let ple = p.input("ple", &[1, g.layers() * g.per_layer, 1, c]);
    // A program may not declare an input it does not read.
    let mut positions = |full: bool| -> Option<Positions> {
        layers.clone().any(|i| g.full[i] == full).then(|| {
            let (cos, sin, mask, d) = if full {
                ("cos_wide", "sin_wide", "full", g.wide)
            } else {
                ("cos", "sin", "window", g.narrow)
            };
            Positions {
                cos: p.input(cos, &[1, 1, c, d]),
                sin: p.input(sin, &[1, 1, c, d]),
                mask: p.input(mask, &[1, 1, c, g.span(full).slots() + c]),
            }
        })
    };
    let (narrow, wide) = (positions(false), positions(true));
    let last = layers.end == g.layers();
    let pick = last.then(|| p.input("pick", &[1, 1, c, 1]));

    let mut sources: Vec<usize> = layers.clone().map(|i| g.source(i)).collect();
    sources.sort_unstable();
    sources.dedup();
    let mut memory = |name: &str, rows: usize, i: usize| p.input(name, &[1, 1, rows, g.head(i)]);
    let slots = |s: usize| g.span(g.full[s]).slots();
    let past: Vec<(usize, V, V)> = sources
        .iter()
        .map(|&s| {
            let k = memory(&format!("k{s}"), slots(s), s);
            (s, k, memory(&format!("v{s}"), slots(s), s))
        })
        .collect();
    let earlier: Vec<(usize, V, V)> = sources
        .iter()
        .filter(|&&s| s < layers.start)
        .map(|&s| {
            let k = memory(&format!("sk{s}"), c, s);
            (s, k, memory(&format!("sv{s}"), c, s))
        })
        .collect();

    let mut net = Net { p, w: weights, g };
    let mut h = x;
    // This chunk's keys and values of source layers in this group.
    let mut made: Vec<(usize, V, V)> = earlier;
    for i in layers {
        let at = if g.full[i] { &wide } else { &narrow };
        let at = at.as_ref().context("no positions")?;
        let source = g.source(i);
        let find = |list: &[(usize, V, V)]| {
            list.iter()
                .find(|m| m.0 == source)
                .map(|m| (m.1.clone(), m.2.clone()))
        };
        let before = find(&past).context("no past for a layer")?;
        let new = if source == i {
            None
        } else {
            Some(find(&made).context("a source layer comes after its reader")?)
        };
        let share = net.p.slice(&ple, 1, i * g.per_layer, (i + 1) * g.per_layer);
        let (next, (k, v)) = net.layer(&h, &share, i, at, before, new)?;
        h = next;
        if source == i {
            made.push((i, k, v));
        }
    }
    if let Some(pick) = pick {
        let normed = net.norm(&h, 1, "norm.weight")?;
        let normed = net.p.transpose(&normed, &[0, 2, 1, 3]);
        h = net.p.matmul(&normed, &pick);
    }
    net.p.output("hidden", &h);
    net.p.finish(dir)
}

#[cfg(test)]
mod tests {
    use super::{integer, rounded, Span};

    /// Positions kept chunk by chunk show each row exactly the past it may attend to.
    #[test]
    fn a_span_shows_each_row_its_positions() {
        const WINDOW: usize = 8;
        const CHUNK: usize = 4;
        for span in [Span::All(64), Span::Recent(WINDOW - 1)] {
            let mut memory = vec![usize::MAX; 2 * span.slots()];
            let mut at = 0;
            for n in [4, 1, 3, 4, 4, 1, 4] {
                for t in 0..CHUNK {
                    let seen: Vec<usize> = (0..span.slots())
                        .filter(|&s| span.sees(s, t, at))
                        .map(|s| memory[2 * s])
                        .collect();
                    let from = match span {
                        Span::All(_) => 0,
                        Span::Recent(_) => (at + t + 1).saturating_sub(WINDOW),
                    };
                    assert_eq!(seen, (from..at).collect::<Vec<_>>(), "{span:?} {at} {t}");
                }
                let new: Vec<usize> = (at..at + n).flat_map(|p| [p, p]).collect();
                span.keep(&mut memory, &new, 2, at);
                at += n;
            }
        }
    }

    #[test]
    fn packed_rows_unpack_low_bits_first_and_offset() {
        assert_eq!(
            (0..4)
                .map(|i| integer(&[0b11_10_01_00], i, 2))
                .collect::<Vec<_>>(),
            [-2, -1, 0, 1]
        );
        assert_eq!([integer(&[0xf0], 0, 4), integer(&[0xf0], 1, 4)], [-8, 7]);
        assert_eq!(integer(&[0x80], 0, 8), -128);
    }

    #[test]
    fn rounding_is_to_eight_bit_steps() {
        assert_eq!(rounded(0.26, 0.5), 0.5);
        assert_eq!(rounded(1000.0, 0.5), 63.5);
        assert_eq!(rounded(-1000.0, 0.5), -64.0);
        assert_eq!(rounded(0.26, 0.0), 0.26);
    }
}
