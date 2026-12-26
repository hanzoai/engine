//! The frozen lower layers and the trained upper layers of a decoder as two separate passes.
//!
//! The lower layers never change, so what they pass on is computed once per example. A checkpoint
//! served in 4 bits differs from its BF16 master in two ways, and an adapter fitted to the exact
//! master alone loses answers to both: its lower layers pass on a moved state, and its trained
//! layers are rounded themselves. So the state is computed a second time from rounded lower layers,
//! and part of the training runs through a copy of the upper layers whose weights carry fresh noise
//! of the size of that rounding. The trained weights stay those of the master.

use hanzo_ml::{Device, Module, Result, Tensor, D};
use hanzo_nn::{Embedding, Linear, RmsNorm};

use crate::lora::LoraLinear;
use crate::qat::{noise_affine4, round_affine4};

/// Tokens that run through the frozen layers in one batch.
const TOGETHER: usize = 8192;

/// A decoder layer that can be copied with other weights.
pub(crate) trait Block: Clone {
    fn run(
        &self,
        xs: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        base_only: bool,
    ) -> Result<Tensor>;

    /// The projections that a 4-bit checkpoint stores rounded.
    fn projections(&mut self) -> Vec<&mut LoraLinear>;

    /// Rounded weights outside of projections: the stacked experts.
    fn stacks(&mut self) -> Vec<&mut Tensor> {
        Vec::new()
    }

    /// The layer with every adapter added to its weight and the sum rounded, as it is served.
    fn rounded(&self, group: usize) -> Result<Self> {
        let mut layer = self.clone();
        for p in layer.projections() {
            *p = LoraLinear::frozen(round_linear(&p.fused()?, group)?);
        }
        for w in layer.stacks() {
            *w = round_affine4(w, group)?;
        }
        Ok(layer)
    }

    /// The layer with fresh noise of the size of the rounding on its frozen weights. The adapters
    /// stay the trained ones.
    fn noisy(&self, group: usize) -> Result<Self> {
        let mut layer = self.clone();
        for p in layer.projections() {
            let base = p.base();
            let weight = noise_affine4(base.weight(), group)?;
            *p = p.with_base(Linear::new(weight, base.bias().cloned()));
        }
        for w in layer.stacks() {
            *w = noise_affine4(w, group)?;
        }
        Ok(layer)
    }
}

fn round_linear(l: &Linear, group: usize) -> Result<Linear> {
    Ok(Linear::new(
        round_affine4(l.weight(), group)?,
        l.bias().cloned(),
    ))
}

/// A decoder's parts, split at its first trained layer.
pub(crate) struct Stack<'a, B> {
    pub embed: &'a Embedding,
    pub layers: &'a [B],
    pub first: usize,
    pub norm: &'a RmsNorm,
    pub head: &'a Linear,
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub device: &'a Device,
}

/// The layers from the first trained one on, with the head.
#[derive(Clone)]
pub(crate) struct Suffix<B> {
    layers: Vec<B>,
    norm: RmsNorm,
    head: Linear,
    cos: Tensor,
    sin: Tensor,
}

impl<B: Block> Stack<'_, B> {
    /// What enters the first trained layer for each `(1, n)` input. With `group`, the lower layers
    /// are rounded to 4 bits in groups of that size, one layer at a time.
    pub fn states(&self, inputs: &[Tensor], group: Option<usize>) -> Result<Vec<Tensor>> {
        // Rows of like length run together, filled up on the right: a causal layer passes nothing
        // from there to earlier positions.
        let mut order: Vec<usize> = (0..inputs.len()).collect();
        order.sort_by_key(|&i| inputs[i].elem_count());
        let mut batches: Vec<Vec<usize>> = Vec::new();
        for i in order {
            match batches.last_mut() {
                Some(b) if (b.len() + 1) * inputs[i].elem_count() <= TOGETHER => b.push(i),
                _ => batches.push(vec![i]),
            }
        }
        let mut states = Vec::with_capacity(batches.len());
        for batch in &batches {
            let longest = batch
                .iter()
                .map(|&i| inputs[i].elem_count())
                .max()
                .unwrap_or(0);
            let fill =
                |&i: &usize| inputs[i].pad_with_zeros(1, 0, longest - inputs[i].elem_count());
            let input = Tensor::cat(&batch.iter().map(fill).collect::<Result<Vec<_>>>()?, 0)?;
            let xs = self.embed.forward(&input)?;
            states.push(match group {
                Some(g) => round_affine4(&xs, g)?,
                None => xs,
            });
        }
        for layer in &self.layers[..self.first] {
            let rounded = group.map(|g| layer.rounded(g)).transpose()?;
            for xs in &mut states {
                let layer = rounded.as_ref().unwrap_or(layer);
                *xs = step(layer, xs, self.cos, self.sin, true)?.detach();
                self.device.synchronize()?;
            }
        }
        let mut out = vec![None; inputs.len()];
        for (batch, xs) in batches.iter().zip(&states) {
            for (row, &i) in batch.iter().enumerate() {
                let kept = xs.narrow(0, row, 1)?.narrow(1, 0, inputs[i].elem_count())?;
                out[i] = Some(kept.force_contiguous()?);
            }
        }
        Ok(out.into_iter().flatten().collect())
    }

    pub fn suffix(&self) -> Suffix<B> {
        Suffix {
            layers: self.layers[self.first..].to_vec(),
            norm: self.norm.clone(),
            head: self.head.clone(),
            cos: self.cos.clone(),
            sin: self.sin.clone(),
        }
    }
}

impl<B: Block> Suffix<B> {
    /// Logits from position `start` on.
    pub fn logits(&self, state: &Tensor, start: usize, base_only: bool) -> Result<Tensor> {
        let mut xs = state.clone();
        for layer in &self.layers {
            xs = step(layer, &xs, &self.cos, &self.sin, base_only)?;
        }
        let kept = xs.dim(1)? - start;
        let xs = self.norm.forward_diff(&xs.narrow(1, start, kept)?)?;
        self.head.forward(&xs)
    }

    /// The upper layers as a 4-bit checkpoint serves them, adapters included.
    pub fn rounded(&self, group: usize) -> Result<Self> {
        let layers = self
            .layers
            .iter()
            .map(|l| l.rounded(group))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            head: round_linear(&self.head, group)?,
            ..self.clone()
        })
    }

    /// The upper layers with fresh noise of the size of the 4-bit rounding.
    pub fn noisy(&self, group: usize) -> Result<Self> {
        let layers = self
            .layers
            .iter()
            .map(|l| l.noisy(group))
            .collect::<Result<_>>()?;
        let head = noise_affine4(self.head.weight(), group)?;
        let head = Linear::new(head, self.head.bias().cloned());
        Ok(Self {
            layers,
            head,
            ..self.clone()
        })
    }
}

fn step<B: Block>(
    layer: &B,
    xs: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    base: bool,
) -> Result<Tensor> {
    let l = xs.dim(1)?;
    let (cos, sin) = (cos.narrow(0, 0, l)?, sin.narrow(0, 0, l)?);
    layer.run(xs, &cos, &sin, causal_mask(l, xs)?.as_ref(), base)
}

fn causal_mask(l: usize, xs: &Tensor) -> Result<Option<Tensor>> {
    if l <= 1 {
        return Ok(None);
    }
    let row = |i: usize| (0..l).map(move |j| if j > i { f32::NEG_INFINITY } else { 0.0 });
    let mask: Vec<f32> = (0..l).flat_map(row).collect();
    let mask = Tensor::from_vec(mask, (1, 1, l, l), xs.device())?;
    Ok(Some(mask.to_dtype(xs.dtype())?))
}

/// `||a - b|| / ||b||`.
pub(crate) fn relative_shift(a: &Tensor, b: &Tensor) -> Result<f64> {
    use hanzo_ml::DType::F32;
    let (a, b) = (
        a.to_dtype(F32)?.flatten_all()?,
        b.to_dtype(F32)?.flatten_all()?,
    );
    let gap = (a - &b)?.sqr()?.sum(D::Minus1)?.to_scalar::<f32>()?;
    let norm = b.sqr()?.sum(D::Minus1)?.to_scalar::<f32>()?;
    Ok(f64::from(gap / norm.max(f32::MIN_POSITIVE)).sqrt())
}

#[cfg(test)]
mod tests {
    use hanzo_ml::{DType, Device, Tensor};

    use crate::client::create_lora_training_client_from_engine;
    use crate::device::{TrainDType, TrainDevice};
    use crate::distill::{run_logit_kl_with_clients, run_with_client, DistillConfig, DistillMode};
    use crate::model::LoraModel;
    use crate::qwen3_5::tests::moe_base;
    use crate::types::LoraConfig;

    fn lora() -> LoraConfig {
        LoraConfig {
            rank: 8,
            alpha: 16.0,
            min_layer: Some(1),
            ..LoraConfig::default()
        }
    }

    #[test]
    fn two_passes_give_the_logits_of_one() {
        let base = moe_base();
        let varmap = hanzo_nn::VarMap::new();
        let model = LoraModel::new(&base.config, &base.weights, &lora(), &varmap).unwrap();
        for var in varmap.all_vars() {
            var.set(&Tensor::randn(0f32, 0.2f32, var.dims(), &Device::Cpu).unwrap())
                .unwrap();
        }
        let upper = model.upper().unwrap();
        let input = Tensor::from_slice(&[3u32, 4, 5, 6, 7, 3], (1, 6), &Device::Cpu).unwrap();
        let exact = model.states(std::slice::from_ref(&input), None).unwrap();
        for (base_only, whole) in [
            (false, model.forward(&input)),
            (true, model.forward_base(&input)),
        ] {
            let whole = whole.unwrap().narrow(1, 2, 4).unwrap();
            let split = upper.logits(&exact[0], 2, base_only).unwrap();
            let gap = (whole - split).unwrap().abs().unwrap().max_all().unwrap();
            assert!(gap.to_scalar::<f32>().unwrap() < 1e-5);
        }
        // Rows of other lengths beside it must not change it.
        let other = Tensor::from_slice(&[7u32, 6, 5], (1, 3), &Device::Cpu).unwrap();
        let both = model.states(&[input.clone(), other], None).unwrap();
        let gap = (&both[0] - &exact[0])
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap();
        assert!(both[1].dim(1).unwrap() == 3 && gap.to_scalar::<f32>().unwrap() < 1e-5);
        let moved = model.states(&[input], Some(32)).unwrap();
        let gap = (&moved[0] - &exact[0])
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap();
        assert!(
            gap.to_scalar::<f32>().unwrap() > 1e-4,
            "rounding must move the state"
        );
    }

    #[test]
    fn answers_hold_on_exact_and_on_rounded_lower_layers() {
        let client =
            || create_lora_training_client_from_engine(moe_base(), lora(), Device::Cpu, DType::F32);
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("rows.jsonl");
        std::fs::write(
            &data,
            "{\"prompt\": \"a b\", \"completion\": \"c d e\"}\n\
             {\"prompt\": \"e c\", \"completion\": \"d a b\", \"use_kl\": true}\n",
        )
        .unwrap();
        let cfg = DistillConfig {
            teacher: "in-memory".into(),
            student: "in-memory".into(),
            prompts: data.clone(),
            mode: DistillMode::LogitKl,
            max_tokens: 16,
            temperature: 0.0,
            kl_beta: 1.0,
            ce_weight: 1.0,
            kl_temperature: 1.0,
            lora: lora(),
            lr: 3e-2,
            steps: 60,
            batch_size: 2,
            out: dir.path().join("out"),
            round_group: Some(32),
            held: Some(data.clone()),
            score_every: 0,
            export_delta: None,
            seed: 7,
            sample_prompt: None,
            device: TrainDevice::Cpu,
            dtype: TrainDType::F32,
        };
        let report = run_with_client(client().unwrap(), &data, &cfg).unwrap();
        let [before, after] = report.train_scores.as_slice() else {
            panic!("two sets of scores")
        };
        assert_eq!((before.len(), after.len()), (2, 2));
        assert!(after[1].state_shift > 0.0 && after[0].state_shift == 0.0);
        for (b, a) in before.iter().zip(after) {
            assert!(
                (b.rows, b.exact_rows, a.exact_rows) == (1, 0, 1),
                "{before:?} -> {after:?}"
            );
        }
        // The whole model gives what the split one was scored on.
        let whole = DistillConfig {
            round_group: None,
            held: None,
            ..cfg
        };
        assert!(run_logit_kl_with_clients(client().unwrap(), None, &data, &whole).is_ok());
    }
}
