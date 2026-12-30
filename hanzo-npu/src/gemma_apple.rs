//! Running the Gemma programs: embeddings and the output head on the CPU, layers in Core ML.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use half::f16;
use objc2::rc::{autoreleasepool, Retained};
use objc2_core_ml::{MLComputeUnits, MLModel};

use crate::apple::{build, data, feature, floats, place, predict, values, Array, Placement};
use crate::gemma::{self, rounded, scalar, Gemma, Packed};
use crate::weights::Weights;

const EMBED: &str = "model.language_model.embed_tokens";
const EMBED_PLE: &str = "model.language_model.embed_tokens_per_layer";

struct Part {
    model: Retained<MLModel>,
    compiled: PathBuf,
}

/// The output head: its table and the scales of what goes in and out.
struct Head {
    table: Packed,
    input: f32,
    output: f32,
    softcap: f32,
}

impl Head {
    fn open(w: &Weights, g: &Gemma) -> Result<Self> {
        let table = Packed::open(w, "lm_head.weight".into(), "lm_head.weight_scale", g.hidden)?;
        let range = |name: &str| scalar(w, &format!("lm_head.{name}_activation_scale"));
        Ok(Self {
            table,
            input: range("input")?,
            output: range("output")?,
            softcap: g.softcap,
        })
    }

    /// The logit of each of `tokens`: the hidden state and the dot product rounded as the
    /// scales say, then soft capped.
    fn logits(&self, w: &Weights, hidden: &[f32], tokens: &[usize]) -> Result<Vec<f32>> {
        let hidden: Vec<f32> = hidden.iter().map(|&h| rounded(h, self.input)).collect();
        let mut row = Vec::with_capacity(self.table.width);
        tokens
            .iter()
            .map(|&t| {
                row.clear();
                self.table.row(w, t, &mut row)?;
                let dot: f32 = row.iter().zip(&hidden).map(|(a, b)| a * b).sum();
                Ok(self.softcap * (rounded(dot, self.output) / self.softcap).tanh())
            })
            .collect()
    }
}

/// Milliseconds spent in each stage, summed over calls.
#[derive(Debug, Default, Clone, Copy)]
pub struct Times {
    pub calls: usize,
    /// Token rows out of the two embedding tables.
    pub embed: f64,
    /// Positions and masks.
    pub inputs: f64,
    /// The per-layer embedding program.
    pub ple: f64,
    /// The layer programs.
    pub layers: f64,
    /// Keys and values out of the programs and into the memory.
    pub memory: f64,
    pub head: f64,
}

fn lap(since: &mut Instant) -> f64 {
    let ms = since.elapsed().as_secs_f64() * 1e3;
    *since = Instant::now();
    ms
}

pub struct Model {
    ple: Part,
    parts: Vec<Part>,
    weights: Weights,
    gemma: Gemma,
    units: MLComputeUnits,
    words: Packed,
    layered: Packed,
    head: Head,
}

/// Keys and values by the layer that owns them.
type Pairs = Vec<(Array, Array)>;

/// A prompt as its model keeps it. It borrows the model that made it and does not change, so
/// every question asked of it follows the same prompt.
pub struct Kept<'a> {
    model: &'a Model,
    /// `[1, 1, slots, head]`, laid out as the layer's span says.
    past: Pairs,
    len: usize,
}

/// One question's answer among its candidates.
pub struct Choice {
    /// The logit of each candidate, in their order.
    pub logits: Vec<f32>,
    pub times: Times,
}

impl Model {
    /// Load the model at `model`, building its Core ML form under `cache` if it is not there.
    /// `neural` runs on the Neural Engine, otherwise the same programs run on the CPU alone.
    pub fn load(model: &Path, cache: &Path, gemma: Gemma, neural: bool) -> Result<Self> {
        let weights = Weights::open(model)?;
        let units = if neural {
            MLComputeUnits::CPUAndNeuralEngine
        } else {
            MLComputeUnits::CPUOnly
        };
        // Every size that shapes a program's inputs.
        let slots = gemma.span(false).slots();
        let tag = format!("gemma.{}x{}.{slots}", gemma.chunk, gemma.context);
        let part = |name: String, write: &dyn Fn(&Path) -> Result<()>| {
            let (model, compiled) = build(cache, &name, units, write)?;
            anyhow::Ok(Part { model, compiled })
        };
        let ple = part(format!("{tag}.ple"), &|dir| {
            gemma::write_ple(&weights, dir, &gemma)
        })?;
        let parts = gemma
            .parts()
            .map(|layers| {
                part(format!("{tag}.{}-{}", layers.start, layers.end), &|dir| {
                    gemma::write(&weights, dir, &gemma, layers.clone())
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let words = Packed::open(
            &weights,
            format!("{EMBED}.embedding_quantized"),
            &format!("{EMBED}.embedding_scale"),
            gemma.hidden,
        )?;
        let layered = Packed::open(
            &weights,
            format!("{EMBED_PLE}.embedding_quantized"),
            &format!("{EMBED_PLE}.embedding_scale"),
            gemma.layers() * gemma.per_layer,
        )?;
        let head = Head::open(&weights, &gemma)?;
        Ok(Self {
            ple,
            parts,
            weights,
            gemma,
            units,
            words,
            layered,
            head,
        })
    }

    pub fn placement(&self) -> Result<Placement> {
        let all = std::iter::once(&self.ple).chain(&self.parts);
        place(all.map(|p| p.compiled.as_path()), self.units)
    }

    /// Run `prompt` through the model and keep it.
    pub fn keep(&self, prompt: &[usize]) -> Result<Kept<'_>> {
        let mut kept = Kept {
            model: self,
            past: self.memory()?,
            len: 0,
        };
        kept.push(prompt, &mut Times::default())?;
        Ok(kept)
    }

    /// Empty memory for every layer that owns keys and values.
    fn memory(&self) -> Result<Pairs> {
        let g = &self.gemma;
        (0..g.shared)
            .map(|i| {
                let shape = [1, 1, g.span(g.full[i]).slots(), g.head(i)];
                Ok((floats(&shape, |_| {})?, floats(&shape, |_| {})?))
            })
            .collect()
    }

    /// The logit of each of `tokens` after a last hidden state, as the model's head gives it.
    pub fn logits(&self, hidden: &[f32], tokens: &[usize]) -> Result<Vec<f32>> {
        self.head.logits(&self.weights, hidden, tokens)
    }

    /// The most likely token after a last hidden state, the lowest of equals.
    pub fn best(&self, hidden: &[f32]) -> Result<usize> {
        let all: Vec<usize> = (0..self.gemma.vocab).collect();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        // The head reads the checkpoint only; the programs are not shared between threads.
        let (w, out) = (&self.weights, &self.head);
        let parts = std::thread::scope(|scope| {
            let jobs: Vec<_> = all
                .chunks(all.len().div_ceil(threads))
                .map(|tokens| scope.spawn(move || out.logits(w, hidden, tokens)))
                .collect();
            jobs.into_iter()
                .map(|j| {
                    j.join()
                        .map_err(|_| anyhow::anyhow!("a head thread failed"))?
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let mut best = (0, f32::NEG_INFINITY);
        for (t, l) in parts.into_iter().flatten().enumerate() {
            if l > best.1 {
                best = (t, l);
            }
        }
        Ok(best.0)
    }

    /// `[1, width, 1, chunk]` holding each token's row of `table` times `scale`.
    fn embed(&self, table: &Packed, tokens: &[usize], scale: f32) -> Result<Array> {
        let (c, width) = (self.gemma.chunk, table.width);
        let mut rows = Vec::with_capacity(tokens.len() * width);
        for &t in tokens {
            table.row(&self.weights, t, &mut rows)?;
        }
        floats(&[1, width, 1, c], |x| {
            for (t, row) in rows.chunks(width).enumerate() {
                for (h, &v) in row.iter().enumerate() {
                    x[h * c + t] = f16::from_f32(v * scale);
                }
            }
        })
    }
}

impl Kept<'_> {
    /// The logit of each of `candidates` after the prompt followed by `question`.
    pub fn choose(&self, question: &[usize], candidates: &[usize]) -> Result<Choice> {
        let mut times = Times::default();
        let hidden = self.after(question, &mut times)?;
        let mut since = Instant::now();
        let logits = self.model.logits(&hidden, candidates)?;
        times.head += lap(&mut since);
        Ok(Choice { logits, times })
    }

    /// Up to `n` tokens following the prompt and `question`, the most likely each time,
    /// ending before one of `stop`.
    pub fn greedy(&self, question: &[usize], n: usize, stop: &[usize]) -> Result<Vec<usize>> {
        let mut times = Times::default();
        let mut own = self.fork()?;
        let mut hidden = own.push(question, &mut times)?;
        let mut out = Vec::new();
        while out.len() < n {
            let token = self.model.best(&hidden)?;
            if stop.contains(&token) {
                break;
            }
            out.push(token);
            if out.len() < n {
                hidden = own.push(&[token], &mut times)?;
            }
        }
        Ok(out)
    }

    /// The hidden state after the last of `tokens`. Up to a chunk of them is one call that
    /// writes nothing back; more take a copy of the memory for all but the last chunk.
    fn after(&self, tokens: &[usize], times: &mut Times) -> Result<Vec<f32>> {
        self.fits(tokens)?;
        let chunk = self.model.gemma.chunk;
        let (head, tail) = tokens.split_at((tokens.len() - 1) / chunk * chunk);
        let own;
        let kept = if head.is_empty() {
            self
        } else {
            let mut fork = self.fork()?;
            fork.push(head, times)?;
            own = fork;
            &own
        };
        autoreleasepool(|_| anyhow::Ok(kept.call(tail, times)?.0))
    }

    fn fits(&self, tokens: &[usize]) -> Result<()> {
        let left = self.model.gemma.context - self.len;
        if tokens.is_empty() || tokens.len() > left {
            bail!("{} tokens do not fit in the {left} left", tokens.len());
        }
        Ok(())
    }

    /// The same prompt in memory of its own.
    fn fork(&self) -> Result<Self> {
        let past = self.model.memory()?;
        for (to, from) in past.iter().zip(&self.past) {
            data(&to.0).copy_from_slice(data(&from.0));
            data(&to.1).copy_from_slice(data(&from.1));
        }
        Ok(Self {
            model: self.model,
            past,
            len: self.len,
        })
    }

    /// Add `tokens` and return the hidden state after the last one.
    fn push(&mut self, tokens: &[usize], times: &mut Times) -> Result<Vec<f32>> {
        self.fits(tokens)?;
        let g = &self.model.gemma;
        let mut hidden = Vec::new();
        for chunk in tokens.chunks(g.chunk) {
            hidden = autoreleasepool(|_| {
                let (hidden, made) = self.call(chunk, times)?;
                let mut since = Instant::now();
                let (n, at) = (chunk.len(), self.len);
                for (i, (kept, new)) in self.past.iter().zip(&made).enumerate() {
                    let (span, d) = (g.span(g.full[i]), g.head(i));
                    for (to, from) in [(&kept.0, &new.0), (&kept.1, &new.1)] {
                        span.keep(data(to), &data(from)[..n * d], d, at);
                    }
                }
                times.memory += lap(&mut since);
                anyhow::Ok(hidden)
            })?;
            self.len += chunk.len();
        }
        Ok(hidden)
    }

    /// One call over up to a chunk of tokens following the memory, which it only reads:
    /// the hidden state after the last token, and the chunk's keys and values by layer.
    fn call(&self, tokens: &[usize], times: &mut Times) -> Result<(Vec<f32>, Pairs)> {
        let model = self.model;
        let g = &model.gemma;
        let (c, n, at) = (g.chunk, tokens.len(), self.len);
        let mut since = Instant::now();
        let x = model.embed(&model.words, tokens, (g.hidden as f32).sqrt())?;
        let token = model.embed(&model.layered, tokens, (g.per_layer as f32).sqrt())?;
        times.calls += 1;
        times.embed += lap(&mut since);
        let output = predict(
            &model.ple.model,
            &[("x".into(), x.clone()), ("token".into(), token)],
        )?;
        let ple = feature(&output, "ple")?;
        times.ple += lap(&mut since);

        let turn = |full: bool, sine: bool| -> Result<Array> {
            let frequencies = g.frequencies(full);
            let half = frequencies.len();
            floats(&[1, 1, c, 2 * half], |out| {
                for (t, row) in out.chunks_mut(2 * half).enumerate() {
                    for (j, v) in row.iter_mut().enumerate() {
                        let angle = (at + t) as f64 * frequencies[j % half];
                        *v = f16::from_f64(if sine { angle.sin() } else { angle.cos() });
                    }
                }
            })
        };
        // A position sees what its span holds for it, then the chunk up to itself.
        let mask = |full: bool| -> Result<Array> {
            let span = g.span(full);
            let slots = span.slots();
            floats(&[1, 1, c, slots + c], |mask| {
                let off = f16::from_f32(-30000.0);
                for (t, row) in mask.chunks_mut(slots + c).enumerate() {
                    for (slot, v) in row[..slots].iter_mut().enumerate() {
                        if !span.sees(slot, t, at) {
                            *v = off;
                        }
                    }
                    row[slots + t + 1..].fill(off);
                }
            })
        };
        let pick = floats(&[1, 1, c, 1], |pick| pick[n - 1] = f16::ONE)?;
        let positions = [
            [
                ("cos", turn(false, false)?),
                ("sin", turn(false, true)?),
                ("window", mask(false)?),
            ],
            [
                ("cos_wide", turn(true, false)?),
                ("sin_wide", turn(true, true)?),
                ("full", mask(true)?),
            ],
        ];

        times.inputs += lap(&mut since);
        let mut x = x;
        // This chunk's keys and values by source layer.
        let mut made: Vec<Option<(Array, Array)>> = vec![None; g.shared];
        for (part, layers) in model.parts.iter().zip(g.parts()) {
            let mut named: Vec<(String, Array)> =
                vec![("x".into(), x.clone()), ("ple".into(), ple.clone())];
            for (full, inputs) in [false, true].into_iter().zip(&positions) {
                if layers.clone().any(|i| g.full[i] == full) {
                    named.extend(inputs.iter().map(|(k, v)| (k.to_string(), v.clone())));
                }
            }
            if layers.end == g.layers() {
                named.push(("pick".into(), pick.clone()));
            }
            let mut sources: Vec<usize> = layers.clone().map(|i| g.source(i)).collect();
            sources.sort_unstable();
            sources.dedup();
            for s in sources {
                named.push((format!("k{s}"), self.past[s].0.clone()));
                named.push((format!("v{s}"), self.past[s].1.clone()));
                if s < layers.start {
                    let (k, v) = made[s].clone().context("a source layer has not run")?;
                    named.push((format!("sk{s}"), k));
                    named.push((format!("sv{s}"), v));
                }
            }
            let output = predict(&part.model, &named)?;
            x = feature(&output, "hidden")?;
            times.layers += lap(&mut since);
            for i in layers.filter(|&i| i < g.shared) {
                // Core ML may pad what it returns; the next call takes it packed.
                let packed = |name: String| -> Result<Array> {
                    let new = values(&*feature(&output, &name)?)?;
                    floats(&[1, 1, c, g.head(i)], |to| {
                        to.iter_mut()
                            .zip(&new)
                            .for_each(|(to, &v)| *to = f16::from_f32(v));
                    })
                };
                made[i] = Some((packed(format!("new_k{i}"))?, packed(format!("new_v{i}"))?));
            }
            times.memory += lap(&mut since);
        }
        let made = made
            .into_iter()
            .map(|new| new.context("a layer made no keys"))
            .collect::<Result<Pairs>>()?;
        let hidden = values(&x)?;
        times.memory += lap(&mut since);
        Ok((hidden, made))
    }
}
