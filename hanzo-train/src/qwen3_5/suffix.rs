//! The frozen lower layers and the trained upper layers as two separate passes.
//!
//! The lower layers never change, so what they pass on is computed once per example. It is computed
//! twice when the checkpoint will be served in 4 bits: rounding the lower layers moves the state
//! that enters the trained layers, and an adapter fitted to the exact states alone does not hold
//! its answers on the moved ones.

use hanzo_ml::{Module, Result, Tensor};
use hanzo_nn::Linear;

use super::{Qwen35FeedForward, Qwen35Layer, Qwen35LoraModel, Qwen35Mixer, Qwen35Mlp};
use crate::lora::LoraLinear;
use crate::qat::round_affine4;

impl LoraLinear {
    fn rounded(&self, group: usize) -> Result<Self> {
        let base = self.base();
        let weight = round_affine4(base.weight(), group)?;
        Ok(Self::frozen(Linear::new(weight, base.bias().cloned())))
    }
}

impl Qwen35Mlp {
    fn rounded(&self, group: usize) -> Result<Self> {
        Ok(Self {
            gate_proj: self.gate_proj.rounded(group)?,
            up_proj: self.up_proj.rounded(group)?,
            down_proj: self.down_proj.rounded(group)?,
        })
    }
}

impl Qwen35Layer {
    /// The layer as a 4-bit checkpoint holds it. Norms, convolution and router keep their precision.
    fn rounded(&self, group: usize) -> Result<Self> {
        let mut layer = self.clone();
        match &mut layer.mixer {
            Qwen35Mixer::Full(m) => {
                for p in [&mut m.q_proj, &mut m.k_proj, &mut m.v_proj, &mut m.o_proj] {
                    *p = p.rounded(group)?;
                }
            }
            Qwen35Mixer::Linear(m) => {
                for p in [
                    &mut m.in_proj_qkv,
                    &mut m.in_proj_z,
                    &mut m.in_proj_b,
                    &mut m.in_proj_a,
                    &mut m.out_proj,
                ] {
                    *p = p.rounded(group)?;
                }
            }
        }
        match &mut layer.mlp {
            Qwen35FeedForward::Dense(m) => *m = m.rounded(group)?,
            Qwen35FeedForward::Moe(m) => {
                m.shared_expert = m.shared_expert.rounded(group)?;
                m.experts_gate_up = round_affine4(&m.experts_gate_up, group)?;
                m.experts_down = round_affine4(&m.experts_down, group)?;
            }
        }
        Ok(layer)
    }
}

impl Qwen35LoraModel {
    /// What enters the first trained layer for each `(1, n)` input. With `group`, the lower layers
    /// carry weights rounded to 4 bits in groups of that size. One layer is rounded at a time.
    pub fn prefix_states(&self, inputs: &[Tensor], group: Option<usize>) -> Result<Vec<Tensor>> {
        let mut states = Vec::with_capacity(inputs.len());
        for input in inputs {
            let xs = self.embed.forward(input)?;
            states.push(match group {
                Some(g) => round_affine4(&xs, g)?,
                None => xs,
            });
        }
        for layer in &self.layers[..self.min_layer] {
            let rounded = group.map(|g| layer.rounded(g)).transpose()?;
            for xs in &mut states {
                *xs = self
                    .step(rounded.as_ref().unwrap_or(layer), xs, true)?
                    .detach();
            }
            self.device.synchronize()?;
        }
        Ok(states)
    }

    /// Logits from position `start` on, for a state from [`Self::prefix_states`].
    pub fn suffix_logits(&self, state: &Tensor, start: usize, base_only: bool) -> Result<Tensor> {
        let mut xs = state.clone();
        for layer in &self.layers[self.min_layer..] {
            xs = self.step(layer, &xs, base_only)?;
        }
        let kept = xs.dim(1)? - start;
        let xs = self.norm.forward_diff(&xs.narrow(1, start, kept)?)?;
        self.lm_head.forward(&xs)
    }

    fn step(&self, layer: &Qwen35Layer, xs: &Tensor, base_only: bool) -> Result<Tensor> {
        let l = xs.dim(1)?;
        let (cos, sin) = (self.cos.narrow(0, 0, l)?, self.sin.narrow(0, 0, l)?);
        layer.forward(xs, &cos, &sin, self.causal_mask(l)?.as_ref(), base_only)
    }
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
        let LoraModel::Qwen35(m) = &model else {
            panic!("wrong family")
        };
        let input = Tensor::from_slice(&[3u32, 4, 5, 6, 7, 3], (1, 6), &Device::Cpu).unwrap();
        let exact = m.prefix_states(std::slice::from_ref(&input), None).unwrap();
        for (base_only, whole) in [(false, m.forward(&input)), (true, m.forward_base(&input))] {
            let whole = whole.unwrap().narrow(1, 2, 4).unwrap();
            let split = m.suffix_logits(&exact[0], 2, base_only).unwrap();
            let gap = (whole - split).unwrap().abs().unwrap().max_all().unwrap();
            assert!(gap.to_scalar::<f32>().unwrap() < 1e-5);
        }
        let moved = m.prefix_states(&[input], Some(32)).unwrap();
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
            drift_group: Some(32),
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
            drift_group: None,
            held: None,
            ..cfg
        };
        assert!(run_logit_kl_with_clients(client().unwrap(), None, &data, &whole).is_ok());
    }
}
