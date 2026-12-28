//! The Qwen3.5 text model as one Core ML function over a fixed chunk of positions.
//!
//! Core ML has no loop the Neural Engine runs, so the gated delta rule of the linear-attention
//! layers is solved in closed form over the chunk. With decay `L(t,s) = exp(g[s+1] + .. + g[t])`,
//! the per-position correction `d` obeys `(I - A) d = b (v - L(t,start) k S)`, where
//! `A = -b(t) L(t,s) k(t).k(s)` is strictly lower triangular. It is solved by forward substitution
//! over blocks of positions, each block's inverse being `(I + A)(I + A^2)(I + A^4)`. Only matrix
//! products remain.
//!
//! Positions past the input's end carry `live = 0`, which makes their decay one and their
//! correction zero.

use std::ops::Range;
use std::path::Path;

use anyhow::{bail, Context, Result};
use half::f16;
use serde_json::Value;

use crate::mil::{Program, V};
use crate::weights::Weights;

/// Keeps a divisor from being zero: float16's smallest normal number.
const FLOOR: f32 = 6.103_515_6e-5;
/// The delta rule runs on values this many times the checkpoint's: the Neural Engine flushes
/// what is below float16's smallest normal to zero, and most of the rule's values are near it.
/// The state is linear in them, and the output is normalized, so the result is the same.
const GAIN: f32 = 64.0;
/// Positions of the delta rule solved together by powers.
const BLOCK: usize = 8;

pub const PREFIX: &str = "model.language_model.";

/// The sizes that fix the graph.
#[derive(Debug, Clone)]
pub struct Shape {
    pub hidden: usize,
    pub layers: usize,
    /// Every `full`th layer is full attention, the others linear.
    pub full: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary: usize,
    pub theta: f64,
    pub key_heads: usize,
    pub key_dim: usize,
    pub value_heads: usize,
    pub value_dim: usize,
    pub kernel: usize,
    pub eps: f32,
    pub vocab: usize,
    /// Positions one call computes.
    pub chunk: usize,
    /// Positions the key/value state holds.
    pub context: usize,
}

impl Shape {
    /// Read a `config.json`, refusing anything this graph does not express.
    pub fn read(model: &Path, chunk: usize, context: usize) -> Result<Self> {
        let config: Value = serde_json::from_slice(&std::fs::read(model.join("config.json"))?)?;
        let text = &config["text_config"];
        if text["model_type"] != "qwen3_5_text" {
            bail!("the Neural Engine graph is for qwen3_5_text models");
        }
        if text["num_experts"].as_u64().unwrap_or(0) > 0 {
            bail!("the Neural Engine graph has no mixture of experts");
        }
        let n = |key: &str| {
            text[key]
                .as_u64()
                .map(|v| v as usize)
                .with_context(|| format!("config.json has no text_config.{key}"))
        };
        let head_dim = n("head_dim")?;
        let rope = &text["rope_parameters"];
        let partial = rope["partial_rotary_factor"].as_f64().unwrap_or(1.0);
        let shape = Self {
            hidden: n("hidden_size")?,
            layers: n("num_hidden_layers")?,
            full: n("full_attention_interval")?,
            intermediate: n("intermediate_size")?,
            heads: n("num_attention_heads")?,
            kv_heads: n("num_key_value_heads")?,
            head_dim,
            rotary: (head_dim as f64 * partial) as usize,
            theta: rope["rope_theta"]
                .as_f64()
                .context("config.json has no rope_theta")?,
            key_heads: n("linear_num_key_heads")?,
            key_dim: n("linear_key_head_dim")?,
            value_heads: n("linear_num_value_heads")?,
            value_dim: n("linear_value_head_dim")?,
            kernel: n("linear_conv_kernel_dim")?,
            eps: text["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            vocab: n("vocab_size")?,
            chunk,
            context,
        };
        if shape.key_heads != shape.value_heads || !chunk.is_power_of_two() || context < 2 * chunk {
            bail!("unsupported shape for the Neural Engine graph: {shape:?}");
        }
        Ok(shape)
    }

    pub fn linear(&self, layer: usize) -> bool {
        (layer + 1) % self.full != 0
    }

    /// The layers of each model the graph is cut into: one full-attention layer and the linear
    /// layers before it. The Neural Engine compiler takes a program of this size.
    pub fn parts(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        (0..self.layers)
            .step_by(self.full)
            .map(|from| from..self.layers.min(from + self.full))
    }
}

fn halves(values: &[f32]) -> Vec<f16> {
    values.iter().map(|&v| f16::from_f32(v)).collect()
}

struct Net<'a> {
    p: Program,
    w: &'a Weights,
    s: &'a Shape,
}

impl Net<'_> {
    /// A constant from checkpoint tensor `name`, plus `offset`, laid out as `shape`.
    fn load(&mut self, name: &str, shape: &[usize], offset: f32) -> Result<V> {
        let (_, mut data) = self.w.float(&format!("{PREFIX}{name}"))?;
        if data.len() != shape.iter().product::<usize>() {
            bail!("{name} has {} values, expected {shape:?}", data.len());
        }
        data.iter_mut().for_each(|v| *v += offset);
        self.p.weight(shape, &halves(&data))
    }

    /// A projection over the channel axis of `[1, C, 1, W]`.
    fn linear(&mut self, x: &V, name: &str, out: usize) -> Result<V> {
        let weight = self.load(&format!("{name}.weight"), &[out, x.shape[1], 1, 1], 0.0)?;
        Ok(self.p.conv(x, &weight, 1))
    }

    /// `x / sqrt(mean(x^2) + eps)` along `axis`. Written out, since the Neural Engine runs
    /// neither `l2_norm` across one axis nor `reduce_l2_norm`. Numerator and denominator are
    /// both divided by the largest magnitude `m`, which keeps the squares of a large residual
    /// inside float16 while `eps` keeps its weight: it counts for much in a vector as small as
    /// the delta rule's output.
    fn rms(&mut self, x: &V, axis: usize, eps: f32) -> Result<V> {
        let size = self.p.abs(x);
        let largest = self.p.max(&size, axis);
        let floor = self.p.scalar(FLOOR)?;
        let largest = self.p.add(&largest, &floor);
        // `m^-1 x`, computed twice over: the Neural Engine squares a tensor coarsely when both
        // operands of the product are the same one.
        let one = self.p.scalar(1.0)?;
        let reciprocal = self.p.div(&one, &largest);
        let again = self.p.mul(x, &reciprocal);
        let x = self.p.div(x, &largest);
        // `eps / m^2` as one root over its reciprocal: the Neural Engine gets the square of a
        // small number wrong, and `m^2` alone underflows.
        let root = self.p.scalar(eps.sqrt())?;
        let over = self.p.div(&root, &largest);
        let inverse = self.p.scalar(eps.sqrt().recip())?;
        let under = self.p.mul(&largest, &inverse);
        let eps = self.p.div(&over, &under);
        let square = self.p.mul(&x, &again);
        let mean = self.p.mean(&square, axis);
        let mean = self.p.add(&mean, &eps);
        let inverse = self.p.rsqrt(&mean, 0.0)?;
        Ok(self.p.mul(&x, &inverse))
    }

    /// `x / sqrt(sum(x^2) + eps)` along `axis`.
    fn unit(&mut self, x: &V, axis: usize) -> Result<V> {
        let n = x.shape[axis] as f32;
        let unit = self.rms(x, axis, self.s.eps / n)?;
        let scale = self.p.scalar(n.sqrt().recip())?;
        Ok(self.p.mul(&unit, &scale))
    }

    /// RMS norm along `axis`, times `weight`.
    fn norm(&mut self, x: &V, axis: usize, weight: &V) -> Result<V> {
        let scaled = self.rms(x, axis, self.s.eps)?;
        Ok(self.p.mul(&scaled, weight))
    }

    /// `log(1 + e^x)`, without overflow.
    fn softplus(&mut self, x: &V) -> Result<V> {
        let size = self.p.abs(x);
        let minus = self.p.scalar(-1.0)?;
        let small = self.p.mul(&size, &minus);
        let small = self.p.exp(&small);
        let one = self.p.scalar(1.0)?;
        let small = self.p.add(&small, &one);
        let small = self.p.log(&small)?;
        let ramp = self.p.relu(x);
        Ok(self.p.add(&ramp, &small))
    }

    fn mlp(&mut self, x: &V, layer: &str) -> Result<V> {
        let gate = self.linear(x, &format!("{layer}.mlp.gate_proj"), self.s.intermediate)?;
        let up = self.linear(x, &format!("{layer}.mlp.up_proj"), self.s.intermediate)?;
        let gate = self.p.silu(&gate);
        let product = self.p.mul(&gate, &up);
        self.linear(&product, &format!("{layer}.mlp.down_proj"), self.s.hidden)
    }

    /// Channels `part` of the projection, through their causal depthwise convolution, which
    /// carries the last `kernel - 1` inputs.
    fn convolved(
        &mut self,
        x: &V,
        layer: usize,
        name: &str,
        part: Range<usize>,
        (project, filter): (&[f32], &[f32]),
        g: &Consts,
    ) -> Result<V> {
        let s = self.s;
        let (n, carried) = (part.len(), s.kernel - 1);
        let rows = &project[part.start * s.hidden..part.end * s.hidden];
        let rows = self.p.weight(&[n, s.hidden, 1, 1], &halves(rows))?;
        let input = self.p.conv(x, &rows, 1);
        let before = self
            .p
            .input(&format!("conv{layer}{name}"), &[1, n, 1, carried]);
        let joined = self.p.concat(&[before.clone(), input], 3);
        let filter = &filter[part.start * s.kernel..part.end * s.kernel];
        let filter = self.p.weight(&[n, 1, 1, s.kernel], &halves(filter))?;
        let mixed = self.p.conv(&joined, &filter, n);
        // The inputs that end the chunk, picked by the one-hot rows of `tail`.
        let tail = g.tail()?;
        let slots: Vec<V> = (0..carried)
            .map(|k| {
                let row = self.p.slice(tail, 1, k, k + 1);
                let picked = self.p.mul(&joined, &row);
                self.p.sum(&picked, 3)
            })
            .collect();
        let next = self.p.concat(&slots, 3);
        self.p.output(&format!("next_conv{layer}{name}"), &next);
        Ok(self.p.silu(&mixed))
    }

    /// The gated delta rule layer, `x` being its normalized input `[1, hidden, 1, C]`.
    #[allow(clippy::too_many_lines)]
    fn recurrent(&mut self, x: &V, i: usize, g: &Consts) -> Result<V> {
        let s = self.s;
        let (c, h, kd, vd) = (s.chunk, s.key_heads, s.key_dim, s.value_dim);
        let base = format!("layers.{i}.linear_attn");
        let (keys, values) = (h * kd, h * vd);
        let width = 2 * keys + values;

        let z = self.linear(x, &format!("{base}.in_proj_z"), values)?;
        let b = self.linear(x, &format!("{base}.in_proj_b"), h)?;
        let a = self.linear(x, &format!("{base}.in_proj_a"), h)?;

        // Query, key and value are projected and convolved apart: the Neural Engine does not
        // compile the depthwise convolution over all their channels at once.
        let (_, project) = self
            .w
            .float(&format!("{PREFIX}{base}.in_proj_qkv.weight"))?;
        let (_, filter) = self.w.float(&format!("{PREFIX}{base}.conv1d.weight"))?;
        if project.len() != width * s.hidden || filter.len() != width * s.kernel {
            bail!("{base} has unexpected projection sizes");
        }
        let q = self.convolved(x, i, "q", 0..keys, (&project, &filter), g)?;
        let k = self.convolved(x, i, "k", keys..2 * keys, (&project, &filter), g)?;
        let v = self.convolved(x, i, "v", 2 * keys..width, (&project, &filter), g)?;

        // [1, heads*d, 1, C] -> [1, heads, C, d]
        let split = |net: &mut Self, v: &V, d: usize| {
            let v = net.p.reshape(v, &[1, h, d, c]);
            net.p.transpose(&v, &[0, 1, 3, 2])
        };
        let q = split(self, &q, kd);
        let k = split(self, &k, kd);
        let v = split(self, &v, vd);
        // The rule's `q / sqrt(d)` is left unscaled and `v` is multiplied up instead.
        let q = self.unit(&q, 3)?;
        let k = self.unit(&k, 3)?;
        let gain = self.p.scalar(GAIN)?;
        let v = self.p.mul(&v, &gain);

        // Gates: beta and the log decay, both zero past the end of the input.
        let beta = self.p.sigmoid(&b);
        let beta = self.p.mul(&beta, &g.live);
        let beta_col = self.p.transpose(&beta, &[0, 1, 3, 2]);
        let (_, a_log) = self.w.float(&format!("{PREFIX}{base}.A_log"))?;
        let rate: Vec<f32> = a_log.iter().map(|v| -v.exp()).collect();
        let rate = self.p.weight(&[1, h, 1, 1], &halves(&rate))?;
        let bias = self.load(&format!("{base}.dt_bias"), &[1, h, 1, 1], 0.0)?;
        let biased = self.p.add(&a, &bias);
        let decay = self.softplus(&biased)?;
        let decay = self.p.mul(&decay, &rate);
        let decay = self.p.mul(&decay, &g.live);

        // since(t) = g[0..=t]; between(t, s) = g[s+1..=t].
        let upto = self.p.mul(&g.lower, &decay);
        let since = self.p.sum(&upto, 3);
        let between = self.p.matmul(&upto, &g.strict);
        let between = self.p.exp(&between);
        let since = self.p.exp(&since);

        let state = self.p.input(&format!("rec{i}"), &[1, h, kd, vd]);
        let ks = self.p.matmul(&k, &state);
        let qs = self.p.matmul(&q, &state);
        let decayed = self.p.mul(&ks, &since);
        let residual = self.p.sub(&v, &decayed);
        let mut d = self.p.mul(&residual, &beta_col);

        let k_t = self.p.transpose(&k, &[0, 1, 3, 2]);
        let kk = self.p.matmul(&k, &k_t);
        let kk = self.p.mul(&kk, &between);
        let negated = self.p.mul(&beta_col, &g.minus);
        let a_all = self.p.mul(&kk, &negated);
        // Forward substitution by blocks. Within a block the inverse is the product of powers;
        // over the whole chunk those powers reach binomial size and overflow float16.
        let inside = self.p.mul(&a_all, &g.inside);
        let across = self.p.mul(&a_all, &g.across);
        let mut power = inside;
        let mut reach = 1;
        let mut blocks_across = across;
        while reach < BLOCK.min(c) {
            let step = self.p.matmul(&power, &d);
            d = self.p.add(&d, &step);
            let step = self.p.matmul(&power, &blocks_across);
            blocks_across = self.p.add(&blocks_across, &step);
            reach *= 2;
            if reach < BLOCK.min(c) {
                // The Neural Engine compiler refuses a matmul of a tensor with itself; the
                // block mask leaves `power` as it is and makes the right operand its own.
                let right = self.p.mul(&power, &g.inside);
                power = self.p.matmul(&power, &right);
            }
        }
        // `d` now solves each block alone; each pass settles one more block.
        let alone = d.clone();
        for _ in 1..c.div_ceil(BLOCK) {
            let step = self.p.matmul(&blocks_across, &d);
            d = self.p.add(&alone, &step);
        }

        let qk = self.p.matmul(&q, &k_t);
        let weights = self.p.mul(&qk, &between);
        let weights = self.p.mul(&weights, &g.lower);
        let added = self.p.matmul(&weights, &d);
        let carried_out = self.p.mul(&qs, &since);
        let y = self.p.add(&carried_out, &added);

        // The state after the chunk.
        let all = self.p.slice(&since, 2, c - 1, c);
        let last = self.p.slice(&between, 2, c - 1, c);
        let last = self.p.transpose(&last, &[0, 1, 3, 2]);
        let scaled = self.p.mul(&d, &last);
        let gained = self.p.matmul(&k_t, &scaled);
        let kept = self.p.mul(&state, &all);
        let next = self.p.add(&kept, &gained);
        self.p.output(&format!("next_rec{i}"), &next);

        let weight = self.load(&format!("{base}.norm.weight"), &[1, 1, 1, vd], 0.0)?;
        let gain = GAIN * (kd as f32).sqrt();
        let y = self.rms(&y, 3, s.eps * gain * gain)?;
        let y = self.p.mul(&y, &weight);
        let z = split(self, &z, vd);
        let z = self.p.silu(&z);
        let y = self.p.mul(&y, &z);
        let y = self.p.transpose(&y, &[0, 1, 3, 2]);
        let y = self.p.reshape(&y, &[1, values, 1, c]);
        self.linear(&y, &format!("{base}.out_proj"), s.hidden)
    }

    /// The full attention layer, with a gated output and rotary partial positions.
    fn attention(&mut self, x: &V, i: usize, g: &Consts) -> Result<V> {
        let s = self.s;
        let (c, n, m, d, len) = (s.chunk, s.heads, s.kv_heads, s.head_dim, s.context);
        let base = format!("layers.{i}.self_attn");

        let qg = self.linear(x, &format!("{base}.q_proj"), n * d * 2)?;
        let qg = self.p.reshape(&qg, &[1, n, 2 * d, c]);
        let q = self.p.slice(&qg, 2, 0, d);
        let gate = self.p.slice(&qg, 2, d, 2 * d);
        let q = self.p.transpose(&q, &[0, 1, 3, 2]);
        let k = self.linear(x, &format!("{base}.k_proj"), m * d)?;
        let k = self.p.reshape(&k, &[1, m, d, c]);
        let k = self.p.transpose(&k, &[0, 1, 3, 2]);
        let v = self.linear(x, &format!("{base}.v_proj"), m * d)?;
        let v = self.p.reshape(&v, &[1, m, d, c]);
        let v = self.p.transpose(&v, &[0, 1, 3, 2]);

        // Qwen3.5 stores norm weights as their offset from one.
        let q_weight = self.load(&format!("{base}.q_norm.weight"), &[1, 1, 1, d], 1.0)?;
        let k_weight = self.load(&format!("{base}.k_norm.weight"), &[1, 1, 1, d], 1.0)?;
        let q = self.norm(&q, 3, &q_weight)?;
        let k = self.norm(&k, 3, &k_weight)?;
        let q = self.rotate(&q, g)?;
        let k = self.rotate(&k, g)?;

        // Past keys and values come in whole; the chunk's own are returned for the caller to
        // append, and attended to from here.
        let group = n / m;
        let scale = self.p.scalar((d as f32).sqrt().recip())?;
        self.p.output(&format!("new_k{i}"), &k);
        self.p.output(&format!("new_v{i}"), &v);
        let mut heads = Vec::with_capacity(m);
        for head in 0..m {
            let past_k = self.p.input(&format!("k{i}_{head}"), &[1, 1, len, d]);
            let past_v = self.p.input(&format!("v{i}_{head}"), &[1, 1, len, d]);
            let k = self.p.slice(&k, 1, head, head + 1);
            let v = self.p.slice(&v, 1, head, head + 1);
            let keys = self.p.concat(&[past_k, k], 2);
            let values = self.p.concat(&[past_v, v], 2);

            let q = self.p.slice(&q, 1, head * group, (head + 1) * group);
            let q = self.p.reshape(&q, &[1, 1, group * c, d]);
            let keys = self.p.transpose(&keys, &[0, 1, 3, 2]);
            let scores = self.p.matmul(&q, &keys);
            let scores = self.p.reshape(&scores, &[1, group, c, len + c]);
            let scores = self.p.mul(&scores, &scale);
            let scores = self.p.add(&scores, g.mask()?);
            let probs = self.p.softmax(&scores, 3);
            let probs = self.p.reshape(&probs, &[1, 1, group * c, len + c]);
            let y = self.p.matmul(&probs, &values);
            heads.push(self.p.reshape(&y, &[1, group, c, d]));
        }
        let y = self.p.concat(&heads, 1);
        let y = self.p.transpose(&y, &[0, 1, 3, 2]);
        let gate = self.p.sigmoid(&gate);
        let y = self.p.mul(&y, &gate);
        let y = self.p.reshape(&y, &[1, n * d, 1, c]);
        self.linear(&y, &format!("{base}.o_proj"), s.hidden)
    }

    /// Rotary positions on the first `rotary` values of each head.
    fn rotate(&mut self, x: &V, g: &Consts) -> Result<V> {
        let (half, d) = (self.s.rotary / 2, self.s.head_dim);
        let low = self.p.slice(x, 3, 0, half);
        let high = self.p.slice(x, 3, half, 2 * half);
        let minus = self.p.mul(&high, &g.minus);
        let rest = self.p.slice(x, 3, 2 * half, d);
        let turned = self.p.concat(&[minus, low, rest], 3);
        let straight = self.p.mul(x, g.cos()?);
        let crossed = self.p.mul(&turned, g.sin()?);
        Ok(self.p.add(&straight, &crossed))
    }
}

struct Consts {
    live: V,
    cos: Option<V>,
    sin: Option<V>,
    mask: Option<V>,
    tail: Option<V>,
    lower: V,
    strict: V,
    /// `col < row`, within a block and across blocks.
    inside: V,
    across: V,
    minus: V,
}

impl Consts {
    fn cos(&self) -> Result<&V> {
        self.cos.as_ref().context("no cos input")
    }

    fn sin(&self) -> Result<&V> {
        self.sin.as_ref().context("no sin input")
    }

    fn mask(&self) -> Result<&V> {
        self.mask.as_ref().context("no mask input")
    }

    fn tail(&self) -> Result<&V> {
        self.tail.as_ref().context("no tail input")
    }
}

/// Write `layers` of the model as a Core ML package in `dir`. Input `x` and output `hidden` are
/// `[1, hidden, 1, chunk]`, except that the last part normalizes and returns the one position
/// `pick` names, as `[1, 1, hidden, 1]`.
pub fn write(weights: &Weights, dir: &Path, shape: &Shape, layers: Range<usize>) -> Result<()> {
    let s = shape;
    let (c, len) = (s.chunk, s.context);
    let mut p = Program::create(dir)?;

    let x = p.input("x", &[1, s.hidden, 1, c]);
    let live = p.input("live", &[1, 1, 1, c]);
    // A program may not declare an input it does not read.
    let attends = layers.clone().any(|i| !s.linear(i));
    let recurs = layers.clone().any(|i| s.linear(i));
    let mut when = |used: bool, name: &str, shape: &[usize]| used.then(|| p.input(name, shape));
    let cos = when(attends, "cos", &[1, 1, c, s.head_dim]);
    let sin = when(attends, "sin", &[1, 1, c, s.head_dim]);
    let mask = when(attends, "mask", &[1, 1, c, len + c]);
    let tail = when(recurs, "tail", &[1, s.kernel - 1, 1, c + s.kernel - 1]);
    let last = layers.end == s.layers;
    let pick = last.then(|| p.input("pick", &[1, 1, c, 1]));

    let triangle = |keep: fn(usize, usize) -> bool| -> Vec<f16> {
        (0..c * c)
            .map(|i| f16::from_f32(f32::from(u8::from(keep(i / c, i % c)))))
            .collect()
    };
    let lower = p.weight(&[1, 1, c, c], &triangle(|row, col| col <= row))?;
    let strict = p.weight(&[1, 1, c, c], &triangle(|row, col| col < row))?;
    let inside = p.weight(
        &[1, 1, c, c],
        &triangle(|row, col| col < row && row / BLOCK == col / BLOCK),
    )?;
    let across = p.weight(
        &[1, 1, c, c],
        &triangle(|row, col| col / BLOCK < row / BLOCK),
    )?;
    let minus = p.scalar(-1.0)?;
    let g = Consts {
        live,
        cos,
        sin,
        mask,
        tail,
        lower,
        strict,
        inside,
        across,
        minus,
    };

    let mut net = Net { p, w: weights, s };
    let mut h = x;
    for i in layers {
        let layer = format!("layers.{i}");
        let w = net.load(
            &format!("{layer}.input_layernorm.weight"),
            &[1, s.hidden, 1, 1],
            1.0,
        )?;
        let normed = net.norm(&h, 1, &w)?;
        let out = if s.linear(i) {
            net.recurrent(&normed, i, &g)?
        } else {
            net.attention(&normed, i, &g)?
        };
        h = net.p.add(&h, &out);
        let w = net.load(
            &format!("{layer}.post_attention_layernorm.weight"),
            &[1, s.hidden, 1, 1],
            1.0,
        )?;
        let normed = net.norm(&h, 1, &w)?;
        let out = net.mlp(&normed, &layer)?;
        h = net.p.add(&h, &out);
    }
    if let Some(pick) = pick {
        let w = net.load("norm.weight", &[1, s.hidden, 1, 1], 1.0)?;
        let normed = net.norm(&h, 1, &w)?;
        let normed = net.p.transpose(&normed, &[0, 2, 1, 3]);
        h = net.p.matmul(&normed, &pick);
    }
    net.p.output("hidden", &h);
    net.p.finish(dir)
}
