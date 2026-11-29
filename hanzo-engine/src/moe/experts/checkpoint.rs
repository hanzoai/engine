use std::cell::OnceCell;
use std::sync::Arc;

use hanzo_ml::{Device, Result, Tensor};
use hanzo_quant::{Shard, ShardedVarBuilder};

use crate::moe::shard;

use super::config::{ExpertProj, MoEExpertsConfig};

/// Reads the experts checkpoint in any on-disk layout (combined `gate_up_proj` vs per-expert, detected once) and yields canonical ENK weights; the caller picks the root prefix.
pub(super) struct ExpertCheckpoint<'a> {
    pub(super) cfg: &'a MoEExpertsConfig,
    vb: ShardedVarBuilder,
    rank: usize,
    world_size: usize,
    pub(super) combined: bool,
    /// Lazily detected orientation for combined 3D checkpoints (`true` = conv-A `[E, in, out]`,
    /// `false` = canonical ENK `[E, out, in]`).
    fused_transposed: OnceCell<bool>,
}

impl<'a> ExpertCheckpoint<'a> {
    pub(super) fn new(
        cfg: &'a MoEExpertsConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<hanzo_quant::Comm>,
    ) -> Self {
        Self::with_rank(cfg, vb, comm.rank(), comm.world_size())
    }

    fn with_rank(
        cfg: &'a MoEExpertsConfig,
        vb: ShardedVarBuilder,
        rank: usize,
        world_size: usize,
    ) -> Self {
        let combined = vb.contains_tensor("gate_up_proj");
        Self {
            cfg,
            vb,
            rank,
            world_size,
            combined,
            fused_transposed: OnceCell::new(),
        }
    }

    /// Canonical ENK stack for one projection:
    /// - `Gate` / `Up`: `[E, inter / world_size, hidden]`
    /// - `Down`: `[E, hidden, inter / world_size]`
    pub(super) fn stacked_proj(&self, proj: ExpertProj) -> Result<Tensor> {
        let cfg = self.cfg;
        let num_experts = cfg.num_experts;
        if self.combined {
            match proj {
                ExpertProj::Gate | ExpertProj::Up => {
                    let inter_shard = self.inter_shard()?;
                    let half_offset = match proj {
                        ExpertProj::Gate => 0,
                        ExpertProj::Up => cfg.moe_intermediate_size,
                        ExpertProj::Down => unreachable!(),
                    };
                    self.read_proj_offset(
                        (num_experts, cfg.moe_intermediate_size * 2, cfg.hidden_size),
                        (num_experts, cfg.hidden_size, cfg.moe_intermediate_size * 2),
                        "gate_up_proj",
                        1,
                        2,
                        half_offset + self.rank * inter_shard,
                        inter_shard,
                    )
                }
                ExpertProj::Down => self.read_proj(
                    (num_experts, cfg.hidden_size, cfg.moe_intermediate_size),
                    (num_experts, cfg.moe_intermediate_size, cfg.hidden_size),
                    "down_proj",
                    2,
                    1,
                ),
            }
        } else {
            let name = proj.per_expert_name();
            let (shape, shard_dim) = match proj {
                ExpertProj::Gate | ExpertProj::Up => {
                    ((cfg.moe_intermediate_size, cfg.hidden_size), 0)
                }
                ExpertProj::Down => ((cfg.hidden_size, cfg.moe_intermediate_size), 1),
            };
            let slabs = (0..num_experts)
                .map(|i| {
                    self.vb.pp(i.to_string()).pp(name).get_with_hints(
                        shape,
                        "weight",
                        shard(shard_dim, self.rank, self.world_size),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            Tensor::stack(&slabs, 0)
        }
    }

    /// Canonical ENK: gate_up `[E, 2*inter/world_size, hidden]`, down `[E, hidden, inter/world_size]`.
    pub(super) fn stacked_enk(&self) -> Result<(Tensor, Tensor)> {
        let cfg = self.cfg;
        let num_experts = cfg.num_experts;
        if self.combined {
            // gate_up concatenates gate and up along the inter dim, so a naive shard of that dim
            // would hand whole gate/up halves to different ranks. Shard each half separately.
            let gate_up = if self.world_size > 1 {
                let gate = self.stacked_proj(ExpertProj::Gate)?;
                let up = self.stacked_proj(ExpertProj::Up)?;
                Tensor::cat(&[&gate, &up], 1)?
            } else {
                self.read_proj(
                    (num_experts, cfg.moe_intermediate_size * 2, cfg.hidden_size),
                    (num_experts, cfg.hidden_size, cfg.moe_intermediate_size * 2),
                    "gate_up_proj",
                    1,
                    2,
                )?
            };
            let down = self.read_proj(
                (num_experts, cfg.hidden_size, cfg.moe_intermediate_size),
                (num_experts, cfg.moe_intermediate_size, cfg.hidden_size),
                "down_proj",
                2,
                1,
            )?;
            Ok((gate_up, down))
        } else {
            // Per-expert nn.Linear weights [out, in]; stacking gives natural ENK directly.
            let mut gate_up_experts = Vec::with_capacity(num_experts);
            let mut down_experts = Vec::with_capacity(num_experts);
            for i in 0..num_experts {
                let expert_vb = self.vb.pp(i.to_string());
                let gate = expert_vb.pp("gate_proj").get_with_hints(
                    (cfg.moe_intermediate_size, cfg.hidden_size),
                    "weight",
                    shard(0, self.rank, self.world_size),
                )?;
                let up = expert_vb.pp("up_proj").get_with_hints(
                    (cfg.moe_intermediate_size, cfg.hidden_size),
                    "weight",
                    shard(0, self.rank, self.world_size),
                )?;
                let down = expert_vb.pp("down_proj").get_with_hints(
                    (cfg.hidden_size, cfg.moe_intermediate_size),
                    "weight",
                    shard(1, self.rank, self.world_size),
                )?;
                gate_up_experts.push(Tensor::cat(&[&gate, &up], 0)?);
                down_experts.push(down);
            }
            Ok((
                Tensor::stack(&gate_up_experts, 0)?,
                Tensor::stack(&down_experts, 0)?,
            ))
        }
    }

    fn inter_shard(&self) -> Result<usize> {
        let inter = self.cfg.moe_intermediate_size;
        if !inter.is_multiple_of(self.world_size) {
            hanzo_ml::bail!(
                "Intermediate size {} is not divisible by world size {}.",
                inter,
                self.world_size
            );
        }
        Ok(inter / self.world_size)
    }

    fn is_fused_transposed(&self) -> Result<bool> {
        if let Some(&transposed) = self.fused_transposed.get() {
            return Ok(transposed);
        }
        let transposed = self.detect_fused_transposed()?;
        let _ = self.fused_transposed.set(transposed);
        Ok(transposed)
    }

    /// Detect whether a combined 3D checkpoint stores conv-A `[E, in, out]` (transposed) vs
    /// canonical ENK `[E, out, in]` by slicing a single row on CPU.
    fn detect_fused_transposed(&self) -> Result<bool> {
        let cfg = self.cfg;
        let num_experts = cfg.num_experts;
        let probe_vb = self.vb.clone().set_device(Device::Cpu);
        let one_row = Shard::Offset {
            dim: 1,
            offset: 0,
            len: 1,
        };

        // At least one of `down_proj` (hidden vs inter) or `gate_up_proj` (2*inter vs hidden)
        // has distinct trailing dimensions for any non-zero hidden/inter sizes.
        if cfg.hidden_size != cfg.moe_intermediate_size && probe_vb.contains_tensor("down_proj") {
            let probe = probe_vb
                .get_with_hints(
                    (num_experts, cfg.hidden_size, cfg.moe_intermediate_size),
                    "down_proj",
                    one_row,
                )
                .or_else(|_| {
                    probe_vb.get_with_hints(
                        (num_experts, cfg.moe_intermediate_size, cfg.hidden_size),
                        "down_proj",
                        one_row,
                    )
                })?;
            let (_, _, dim2) = probe.dims3()?;
            if dim2 == cfg.moe_intermediate_size {
                Ok(false)
            } else if dim2 == cfg.hidden_size {
                Ok(true)
            } else {
                hanzo_ml::bail!(
                    "Unexpected `down_proj` trailing dimension {dim2}; expected {} or {}.",
                    cfg.moe_intermediate_size,
                    cfg.hidden_size
                );
            }
        } else if cfg.hidden_size != cfg.moe_intermediate_size * 2 {
            let probe = probe_vb
                .get_with_hints(
                    (num_experts, cfg.moe_intermediate_size * 2, cfg.hidden_size),
                    "gate_up_proj",
                    one_row,
                )
                .or_else(|_| {
                    probe_vb.get_with_hints(
                        (num_experts, cfg.hidden_size, cfg.moe_intermediate_size * 2),
                        "gate_up_proj",
                        one_row,
                    )
                })?;
            let (_, _, dim2) = probe.dims3()?;
            if dim2 == cfg.hidden_size {
                Ok(false)
            } else if dim2 == cfg.moe_intermediate_size * 2 {
                Ok(true)
            } else {
                hanzo_ml::bail!(
                    "Unexpected `gate_up_proj` trailing dimension {dim2}; expected {} or {}.",
                    cfg.hidden_size,
                    cfg.moe_intermediate_size * 2
                );
            }
        } else {
            Ok(false)
        }
    }

    /// Read a combined `[E, out, in]` projection; the detected orientation fixes the layout.
    fn read_proj(
        &self,
        canonical: (usize, usize, usize),
        transposed: (usize, usize, usize),
        name: &str,
        canonical_shard: usize,
        transposed_shard: usize,
    ) -> Result<Tensor> {
        if self.is_fused_transposed()? {
            self.vb
                .get_with_hints(
                    transposed,
                    name,
                    shard(transposed_shard, self.rank, self.world_size),
                )
                .and_then(|t| t.transpose(1, 2)?.contiguous())
        } else {
            self.vb.get_with_hints(
                canonical,
                name,
                shard(canonical_shard, self.rank, self.world_size),
            )
        }
    }

    /// Like `read_proj`, but slicing an explicit offset range of the sharded dim.
    #[allow(clippy::too_many_arguments)]
    fn read_proj_offset(
        &self,
        canonical: (usize, usize, usize),
        transposed: (usize, usize, usize),
        name: &str,
        canonical_dim: usize,
        transposed_dim: usize,
        offset: usize,
        len: usize,
    ) -> Result<Tensor> {
        if self.is_fused_transposed()? {
            self.vb
                .get_with_hints(
                    transposed,
                    name,
                    Shard::Offset {
                        dim: transposed_dim,
                        offset,
                        len,
                    },
                )
                .and_then(|t| t.transpose(1, 2)?.contiguous())
        } else {
            self.vb.get_with_hints(
                canonical,
                name,
                Shard::Offset {
                    dim: canonical_dim,
                    offset,
                    len,
                },
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::DType;

    const E: usize = 4;
    const INTER: usize = 8;
    const HIDDEN: usize = 12;

    fn write_st(path: &std::path::Path, tensors: Vec<(String, Tensor)>) {
        hanzo_ml::safetensors::save(&tensors.into_iter().collect(), path).unwrap();
    }

    fn loader_vb(path: &std::path::Path) -> ShardedVarBuilder {
        unsafe {
            hanzo_quant::ShardedSafeTensors::sharded(
                &[path],
                DType::F32,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )
            .unwrap()
        }
    }

    fn assert_close(a: &Tensor, b: &Tensor) {
        assert_eq!(a.dims(), b.dims(), "shape mismatch");
        let diff = (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-6, "max diff {diff}");
    }

    #[test]
    fn stacked_proj_matches_stacked_enk_all_layouts() -> Result<()> {
        let cfg = MoEExpertsConfig {
            num_experts: E,
            num_experts_per_tok: 2,
            hidden_size: HIDDEN,
            moe_intermediate_size: INTER,
        };
        let comm = Arc::new(hanzo_quant::Comm::from_device(
            hanzo_quant::Id::new(),
            &Device::Cpu,
            0,
            1,
        )?);

        let gate_up = Tensor::randn(0f32, 1f32, (E, 2 * INTER, HIDDEN), &Device::Cpu)?;
        let down = Tensor::randn(0f32, 1f32, (E, HIDDEN, INTER), &Device::Cpu)?;

        // Combined `gate_up_proj` + `down_proj`, both canonical and transposed orientations.
        for transposed in [false, true] {
            let dir = tempfile::tempdir()?;
            let file = dir.path().join("model.safetensors");
            let (gu_t, dn_t) = if transposed {
                (
                    gate_up.transpose(1, 2)?.contiguous()?,
                    down.transpose(1, 2)?.contiguous()?,
                )
            } else {
                (gate_up.clone(), down.clone())
            };
            write_st(
                &file,
                vec![
                    ("gate_up_proj".to_string(), gu_t),
                    ("down_proj".to_string(), dn_t),
                ],
            );

            let ckpt = ExpertCheckpoint::new(&cfg, loader_vb(&file), &comm);
            assert!(ckpt.combined);
            let (gu, dn) = ckpt.stacked_enk()?;
            assert_close(&gu, &gate_up);
            assert_close(&dn, &down);
            assert_close(
                &ckpt.stacked_proj(ExpertProj::Gate)?,
                &gu.narrow(1, 0, INTER)?,
            );
            assert_close(
                &ckpt.stacked_proj(ExpertProj::Up)?,
                &gu.narrow(1, INTER, INTER)?,
            );
            assert_close(&ckpt.stacked_proj(ExpertProj::Down)?, &dn);
        }

        // Per-expert `{i}.{gate,up,down}_proj.weight` layout.
        {
            let dir = tempfile::tempdir()?;
            let file = dir.path().join("model.safetensors");
            let mut tensors = Vec::new();
            for i in 0..E {
                tensors.push((
                    format!("{i}.gate_proj.weight"),
                    gate_up.get(i)?.narrow(0, 0, INTER)?.contiguous()?,
                ));
                tensors.push((
                    format!("{i}.up_proj.weight"),
                    gate_up.get(i)?.narrow(0, INTER, INTER)?.contiguous()?,
                ));
                tensors.push((format!("{i}.down_proj.weight"), down.get(i)?));
            }
            write_st(&file, tensors);

            let ckpt = ExpertCheckpoint::new(&cfg, loader_vb(&file), &comm);
            assert!(!ckpt.combined);
            let (gu, dn) = ckpt.stacked_enk()?;
            assert_close(&gu, &gate_up);
            assert_close(&dn, &down);
            assert_close(
                &ckpt.stacked_proj(ExpertProj::Gate)?,
                &gu.narrow(1, 0, INTER)?,
            );
            assert_close(
                &ckpt.stacked_proj(ExpertProj::Up)?,
                &gu.narrow(1, INTER, INTER)?,
            );
            assert_close(&ckpt.stacked_proj(ExpertProj::Down)?, &dn);
        }

        Ok(())
    }

    #[test]
    fn stacked_proj_matches_stacked_enk_with_tp_sharding() -> Result<()> {
        let cfg = MoEExpertsConfig {
            num_experts: E,
            num_experts_per_tok: 2,
            hidden_size: HIDDEN,
            moe_intermediate_size: INTER,
        };
        let world_size = 2;
        let inter_shard = INTER / world_size;

        let gate_up = Tensor::randn(0f32, 1f32, (E, 2 * INTER, HIDDEN), &Device::Cpu)?;
        let down = Tensor::randn(0f32, 1f32, (E, HIDDEN, INTER), &Device::Cpu)?;

        // Combined layout (canonical and transposed) across all TP ranks.
        for transposed in [false, true] {
            let dir = tempfile::tempdir()?;
            let file = dir.path().join("model.safetensors");
            let (gu_t, dn_t) = if transposed {
                (
                    gate_up.transpose(1, 2)?.contiguous()?,
                    down.transpose(1, 2)?.contiguous()?,
                )
            } else {
                (gate_up.clone(), down.clone())
            };
            write_st(
                &file,
                vec![
                    ("gate_up_proj".to_string(), gu_t),
                    ("down_proj".to_string(), dn_t),
                ],
            );

            for rank in 0..world_size {
                let ckpt = ExpertCheckpoint::with_rank(&cfg, loader_vb(&file), rank, world_size);
                let (gu, dn) = ckpt.stacked_enk()?;
                let expected_gate = gate_up.narrow(1, rank * inter_shard, inter_shard)?;
                let expected_up = gate_up.narrow(1, INTER + rank * inter_shard, inter_shard)?;
                let expected_down = down.narrow(2, rank * inter_shard, inter_shard)?;

                assert_close(&gu, &Tensor::cat(&[&expected_gate, &expected_up], 1)?);
                assert_close(&dn, &expected_down);
                assert_close(&ckpt.stacked_proj(ExpertProj::Gate)?, &expected_gate);
                assert_close(&ckpt.stacked_proj(ExpertProj::Up)?, &expected_up);
                assert_close(&ckpt.stacked_proj(ExpertProj::Down)?, &expected_down);
                assert_close(
                    &ckpt.stacked_proj(ExpertProj::Gate)?,
                    &gu.narrow(1, 0, inter_shard)?,
                );
                assert_close(
                    &ckpt.stacked_proj(ExpertProj::Up)?,
                    &gu.narrow(1, inter_shard, inter_shard)?,
                );
                assert_close(&ckpt.stacked_proj(ExpertProj::Down)?, &dn);
            }
        }

        // Per-expert layout across all TP ranks.
        {
            let dir = tempfile::tempdir()?;
            let file = dir.path().join("model.safetensors");
            let mut tensors = Vec::new();
            for i in 0..E {
                tensors.push((
                    format!("{i}.gate_proj.weight"),
                    gate_up.get(i)?.narrow(0, 0, INTER)?.contiguous()?,
                ));
                tensors.push((
                    format!("{i}.up_proj.weight"),
                    gate_up.get(i)?.narrow(0, INTER, INTER)?.contiguous()?,
                ));
                tensors.push((format!("{i}.down_proj.weight"), down.get(i)?));
            }
            write_st(&file, tensors);

            for rank in 0..world_size {
                let ckpt = ExpertCheckpoint::with_rank(&cfg, loader_vb(&file), rank, world_size);
                let (gu, dn) = ckpt.stacked_enk()?;
                let expected_gate = gate_up.narrow(1, rank * inter_shard, inter_shard)?;
                let expected_up = gate_up.narrow(1, INTER + rank * inter_shard, inter_shard)?;
                let expected_down = down.narrow(2, rank * inter_shard, inter_shard)?;

                assert_close(&gu, &Tensor::cat(&[&expected_gate, &expected_up], 1)?);
                assert_close(&dn, &expected_down);
                assert_close(&ckpt.stacked_proj(ExpertProj::Gate)?, &expected_gate);
                assert_close(&ckpt.stacked_proj(ExpertProj::Up)?, &expected_up);
                assert_close(&ckpt.stacked_proj(ExpertProj::Down)?, &expected_down);
            }
        }

        Ok(())
    }

    #[test]
    fn stacked_proj_handles_square_combined_shapes() -> Result<()> {
        // Test both `hidden == 2 * inter` (square gate_up_proj) and `hidden == inter` (square down_proj).
        for (hidden, inter) in [(16, 8), (8, 8)] {
            let cfg = MoEExpertsConfig {
                num_experts: E,
                num_experts_per_tok: 2,
                hidden_size: hidden,
                moe_intermediate_size: inter,
            };
            let gate_up = Tensor::randn(0f32, 1f32, (E, 2 * inter, hidden), &Device::Cpu)?;
            let down = Tensor::randn(0f32, 1f32, (E, hidden, inter), &Device::Cpu)?;

            for transposed in [false, true] {
                let dir = tempfile::tempdir()?;
                let file = dir.path().join("model.safetensors");
                let (gu_t, dn_t) = if transposed {
                    (
                        gate_up.transpose(1, 2)?.contiguous()?,
                        down.transpose(1, 2)?.contiguous()?,
                    )
                } else {
                    (gate_up.clone(), down.clone())
                };
                write_st(
                    &file,
                    vec![
                        ("gate_up_proj".to_string(), gu_t),
                        ("down_proj".to_string(), dn_t),
                    ],
                );

                let ckpt = ExpertCheckpoint::with_rank(&cfg, loader_vb(&file), 0, 1);
                assert_close(
                    &ckpt.stacked_proj(ExpertProj::Gate)?,
                    &gate_up.narrow(1, 0, inter)?,
                );
                assert_close(
                    &ckpt.stacked_proj(ExpertProj::Up)?,
                    &gate_up.narrow(1, inter, inter)?,
                );
                assert_close(&ckpt.stacked_proj(ExpertProj::Down)?, &down);
            }
        }
        Ok(())
    }

    #[test]
    fn stacked_proj_rejects_indivisible_world_size() -> Result<()> {
        let cfg = MoEExpertsConfig {
            num_experts: E,
            num_experts_per_tok: 2,
            hidden_size: HIDDEN,
            moe_intermediate_size: INTER,
        };
        let gate_up = Tensor::randn(0f32, 1f32, (E, 2 * INTER, HIDDEN), &Device::Cpu)?;
        let down = Tensor::randn(0f32, 1f32, (E, HIDDEN, INTER), &Device::Cpu)?;
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("model.safetensors");
        write_st(
            &file,
            vec![
                ("gate_up_proj".to_string(), gate_up),
                ("down_proj".to_string(), down),
            ],
        );

        let ckpt = ExpertCheckpoint::with_rank(&cfg, loader_vb(&file), 0, 3);
        assert!(ckpt.stacked_proj(ExpertProj::Gate).is_err());
        assert!(ckpt.stacked_proj(ExpertProj::Up).is_err());
        Ok(())
    }
}
