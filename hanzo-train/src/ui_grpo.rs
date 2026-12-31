//! Pure-Rust verifiable UI grounding rewards and differentiable GRPO-RLVR token loss.
//!
//! Implements:
//! - Deterministic UI action parsing ([`parse_ui_action`]) for JSON actions
//!   `{"act":"click|drag|type|scroll","x":...,"y":...,"to_x":...,"to_y":...,"text":...}`.
//! - Verifiable GUI grounding rewards ([`score_ui_action`], [`score_ui_response`]) combining:
//!   - JSON schema validity (`+0.15`)
//!   - Action-type match (`+0.20`)
//!   - Spatial grounding (`+0.45`: exact inside `[x1, y1, x2, y2]` + smooth center-distance
//!     shaping; drag start/endpoint accuracy + IoU)
//!   - Normalized typed-text match (`+0.20`)
//! - Group-normalized GRPO advantages ([`group_normalize_advantages`]).
//! - Differentiable PPO-clipped + Schulman K3 KL token loss ([`grpo_rlvr_token_loss`],
//!   matching `hanzo-engine`'s `zen7_qat::grpo_rlvr_token_loss` exact analytic clip mask
//!   and unbiased non-negative K3 KL estimator) in pure Candle / `hanzo-ml` autograd.

use std::collections::BTreeMap;

use hanzo_ml::{DType, Result, Tensor, D};
use serde::{Deserialize, Serialize};

use crate::types::UiActionTarget;

/// Reward weights summing to `1.00`.
pub const WEIGHT_SCHEMA: f32 = 0.15;
pub const WEIGHT_ACTION: f32 = 0.20;
pub const WEIGHT_SPATIAL: f32 = 0.45;
pub const WEIGHT_TEXT: f32 = 0.20;

/// Parsed UI action JSON emitted by a multimodal GUI agent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiAction {
    #[serde(alias = "action")]
    pub act: String,
    #[serde(default)]
    pub x: Option<f32>,
    #[serde(default)]
    pub y: Option<f32>,
    #[serde(default)]
    pub to_x: Option<f32>,
    #[serde(default)]
    pub to_y: Option<f32>,
    #[serde(default)]
    pub text: Option<String>,
    /// Optional predicted bounding box `[x1, y1, x2, y2]` in normalized `0..1000` space.
    #[serde(default)]
    pub bbox: Option<[f32; 4]>,
}

/// Detailed deterministic reward breakdown for a predicted UI action.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UiRewardBreakdown {
    pub schema_valid: bool,
    pub schema: f32,
    pub action: f32,
    pub spatial: f32,
    pub text: f32,
    pub total: f32,
    pub inside_bbox: bool,
    pub iou: Option<f32>,
}

fn is_valid_action_verb(act: &str) -> bool {
    matches!(act, "click" | "drag" | "type" | "scroll")
}

fn validate_action_fields(mut a: UiAction) -> Option<UiAction> {
    a.act = a.act.trim().to_ascii_lowercase();
    if !is_valid_action_verb(&a.act) {
        return None;
    }
    for coord in [a.x, a.y, a.to_x, a.to_y].into_iter().flatten() {
        if !coord.is_finite() {
            return None;
        }
    }
    if let Some(b) = a.bbox {
        if !b.iter().all(|v| v.is_finite()) {
            return None;
        }
    }
    Some(a)
}

/// Extract the first balanced top-level `{ ... }` JSON object from `text`, respecting strings.
fn extract_first_json_object(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (rel, &b) in bytes[start..].iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&text[start..=start + rel]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Parse a structured UI action JSON object (`click|drag|type|scroll`) from model output.
/// Accepts raw JSON, markdown-fenced JSON, or assistant prose wrapping a JSON object.
pub fn parse_ui_action(text: &str) -> Option<UiAction> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(parsed) = serde_json::from_str::<UiAction>(trimmed) {
        return validate_action_fields(parsed);
    }
    let slice = extract_first_json_object(trimmed)?;
    let parsed = serde_json::from_str::<UiAction>(slice).ok()?;
    validate_action_fields(parsed)
}

/// Canonicalize `[x1, y1, x2, y2]` into ordered `(x1 <= x2, y1 <= y2)`.
fn canonical_bbox(b: [f32; 4]) -> [f32; 4] {
    [b[0].min(b[2]), b[1].min(b[3]), b[0].max(b[2]), b[1].max(b[3])]
}

/// Exact Intersection-over-Union (IoU) between two `[x1, y1, x2, y2]` bounding boxes in `[0, 1]`.
pub fn bbox_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let a = canonical_bbox(a);
    let b = canonical_bbox(b);
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1e-9 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

/// Score a single `(x, y)` point against a normalized `0..1000` target bbox `[x1, y1, x2, y2]`.
/// Returns `(score_in_0_to_1, inside_bbox)`:
/// - Strictly inside bbox: `[0.85, 1.00]` with smooth center-distance bonus (`1.00` at exact center).
/// - Outside bbox: smooth exponential center-distance shaping in `[0.0, 0.45]` so every inside hit
///   strictly beats every outside miss while preserving dense gradient signal toward the target.
fn point_bbox_score(px: f32, py: f32, raw_bbox: [f32; 4]) -> (f32, bool) {
    let [x1, y1, x2, y2] = canonical_bbox(raw_bbox);
    let cx = 0.5 * (x1 + x2);
    let cy = 0.5 * (y1 + y2);
    let half_diag = (0.5 * (x2 - x1)).hypot(0.5 * (y2 - y1)).max(1.0);
    let dist = (px - cx).hypot(py - cy);
    let inside = px >= x1 && px <= x2 && py >= y1 && py <= y2;
    if inside {
        let center_prox = (1.0 - (dist / half_diag).min(1.0)).clamp(0.0, 1.0);
        (0.85 + 0.15 * center_prox, true)
    } else {
        // Outside bbox: smooth decay with distance from nearest edge + center shaping, capped at 0.45.
        let dx = if px < x1 {
            x1 - px
        } else if px > x2 {
            px - x2
        } else {
            0.0
        };
        let dy = if py < y1 {
            y1 - py
        } else if py > y2 {
            py - y2
        } else {
            0.0
        };
        let edge_dist = dx.hypot(dy);
        let shaped = 0.45 * (-edge_dist / 120.0).exp() * (-dist / 600.0).exp();
        (shaped.clamp(0.0, 0.45), false)
    }
}

fn normalize_text(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Normalized character bigram Dice similarity in `[0, 1]` for smooth partial text credit.
fn normalized_text_similarity(pred: &str, target: &str) -> f32 {
    let a = normalize_text(pred);
    let b = normalize_text(target);
    if a == b {
        return 1.0;
    }
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.len() < 2 || bc.len() < 2 {
        return if a.contains(&b) || b.contains(&a) {
            0.5
        } else {
            0.0
        };
    }
    let mut a_bi: BTreeMap<(char, char), usize> = BTreeMap::new();
    for w in ac.windows(2) {
        *a_bi.entry((w[0], w[1])).or_insert(0) += 1;
    }
    let mut b_bi: BTreeMap<(char, char), usize> = BTreeMap::new();
    for w in bc.windows(2) {
        *b_bi.entry((w[0], w[1])).or_insert(0) += 1;
    }
    let mut overlap = 0usize;
    for (k, &ca) in &a_bi {
        if let Some(&cb) = b_bi.get(k) {
            overlap += ca.min(cb);
        }
    }
    let total = (ac.len() - 1) + (bc.len() - 1);
    ((2.0 * overlap as f32) / (total as f32)).clamp(0.0, 0.99)
}

/// Deterministically score a parsed [`UiAction`] against a ground-truth [`UiActionTarget`].
///
/// Reward budget (`[0.0, 1.0]`):
/// - `schema`: `+0.15` (valid parsed UI action JSON)
/// - `action`: `+0.20` (exact action verb match: `click | drag | type | scroll`)
/// - `spatial`: `+0.45` (click inside bbox + smooth center shaping; drag start + end + optional IoU)
/// - `text`: `+0.20` (normalized typed-text match when `expected_text` is present, or `+0.20`
///   when no text payload is expected and none is spuriously hallucinated)
pub fn score_ui_action(pred: &UiAction, target: &UiActionTarget) -> UiRewardBreakdown {
    let target_act = target.action.trim().to_ascii_lowercase();
    let schema = WEIGHT_SCHEMA;
    let action_match = pred.act == target_act;
    let action = if action_match { WEIGHT_ACTION } else { 0.0 };

    let mut iou_out: Option<f32> = None;
    let mut inside_bbox = false;

    let spatial_unit = match target_act.as_str() {
        "drag" => {
            let start_s = match (pred.x, pred.y, target.bbox) {
                (Some(px), Some(py), Some(tb)) => {
                    let (s, ins) = point_bbox_score(px, py, tb);
                    inside_bbox = ins;
                    s
                }
                (_, _, None) => 1.0,
                _ => 0.0,
            };
            let end_s = match (pred.to_x, pred.to_y, target.end_bbox) {
                (Some(tx), Some(ty), Some(eb)) => {
                    let (s, ins_end) = point_bbox_score(tx, ty, eb);
                    inside_bbox = inside_bbox && ins_end;
                    // Also compute drag-span bounding box IoU between predicted drag and target centers.
                    if let (Some(px), Some(py), Some(sb)) = (pred.x, pred.y, target.bbox) {
                        let sc = canonical_bbox(sb);
                        let ec = canonical_bbox(eb);
                        let target_span = [
                            0.5 * (sc[0] + sc[2]),
                            0.5 * (sc[1] + sc[3]),
                            0.5 * (ec[0] + ec[2]),
                            0.5 * (ec[1] + ec[3]),
                        ];
                        let pred_span = [px, py, tx, ty];
                        let span_iou = bbox_iou(pred_span, target_span);
                        iou_out = Some(span_iou);
                        0.75 * s + 0.25 * span_iou
                    } else {
                        s
                    }
                }
                (_, _, None) => start_s,
                _ => 0.0,
            };
            0.5 * start_s + 0.5 * end_s
        }
        _ => match (pred.x, pred.y, target.bbox) {
            (Some(px), Some(py), Some(tb)) => {
                let (s, ins) = point_bbox_score(px, py, tb);
                inside_bbox = ins;
                if let Some(pb) = pred.bbox {
                    let iou = bbox_iou(pb, tb);
                    iou_out = Some(iou);
                    0.75 * s + 0.25 * iou
                } else {
                    s
                }
            }
            (_, _, Some(tb)) => {
                if let Some(pb) = pred.bbox {
                    let iou = bbox_iou(pb, tb);
                    iou_out = Some(iou);
                    inside_bbox = iou >= 0.5;
                    iou
                } else {
                    0.0
                }
            }
            (_, _, None) => 1.0,
        },
    };
    let spatial = WEIGHT_SPATIAL * spatial_unit.clamp(0.0, 1.0);

    let text_unit = match target.expected_text.as_deref() {
        Some(want) => match pred.text.as_deref() {
            Some(got) => normalized_text_similarity(got, want),
            None => 0.0,
        },
        None => {
            if pred.text.as_deref().is_none_or(|s| s.trim().is_empty()) {
                1.0
            } else {
                0.5
            }
        }
    };
    let text = WEIGHT_TEXT * text_unit.clamp(0.0, 1.0);
    let total = (schema + action + spatial + text).clamp(0.0, 1.0);

    UiRewardBreakdown {
        schema_valid: true,
        schema,
        action,
        spatial,
        text,
        total,
        inside_bbox,
        iou: iou_out,
    }
}

/// Parse and score raw model response text against a ground-truth [`UiActionTarget`].
/// Returns all-zero breakdown when `response` is not valid UI action JSON.
pub fn score_ui_response(response: &str, target: &UiActionTarget) -> UiRewardBreakdown {
    match parse_ui_action(response) {
        Some(act) => score_ui_action(&act, target),
        None => UiRewardBreakdown::default(),
    }
}

/// Group-normalize raw rollout rewards `r_1..r_G` into GRPO advantages:
/// `A_i = (r_i - mean(r)) / (std(r) + eps)`.
/// Returns all `0.0` when the group has `< 2` samples or zero reward variance.
pub fn group_normalize_advantages(rewards: &[f64], eps: f64) -> Vec<f64> {
    let g = rewards.len();
    if g < 2 {
        return vec![0.0; g];
    }
    let mean = rewards.iter().sum::<f64>() / (g as f64);
    let var = rewards
        .iter()
        .map(|&r| (r - mean) * (r - mean))
        .sum::<f64>()
        / (g as f64);
    let std = var.sqrt();
    if std < eps.max(1e-12) {
        return vec![0.0; g];
    }
    rewards.iter().map(|&r| (r - mean) / (std + eps)).collect()
}

/// Differentiable GRPO-RLVR PPO-clipped + Schulman K3 KL token loss in pure `hanzo-ml` autograd
/// (exact mathematical match to `hanzo-engine`'s `zen7_qat::grpo_rlvr_token_loss`).
///
/// - `logits_f32`: `[c_len, vocab]` raw logits for the generated completion tokens (differentiable).
/// - `target_ids`: `[c_len]` generated token IDs.
/// - `advantage`: group-normalized scalar advantage `A` (`> 0` reinforces, `< 0` suppresses).
/// - `old_logprobs`: optional behavior-policy log-probs (`None` => on-policy `r_t = 1.0`).
/// - `ref_logprobs`: optional frozen reference-policy log-probs for Schulman K3 KL penalty.
/// - `clip_eps`: PPO clip epsilon (`>= 0`, e.g. `0.2`).
/// - `kl_beta`: Schulman K3 KL weight (`>= 0`, e.g. `0.04`).
///
/// Uses an exact analytic clip mask (`A >= 0` clips `r > 1 + eps`; `A < 0` clips `r < 1 - eps`)
/// so the gradient in the clipped region is identically `0.0`.
///
/// Returns `(total_loss_tensor, ppo_scalar, k3_kl_scalar, clip_fraction)`.
pub fn grpo_rlvr_token_loss(
    logits_f32: &Tensor,
    target_ids: &[u32],
    advantage: f64,
    old_logprobs: Option<&[f32]>,
    ref_logprobs: Option<&[f32]>,
    clip_eps: f64,
    kl_beta: f64,
) -> Result<(Tensor, f64, f64, f64)> {
    let c_len = target_ids.len();
    if c_len == 0 {
        hanzo_ml::bail!("grpo_rlvr_token_loss requires at least 1 target token");
    }
    if !advantage.is_finite() {
        hanzo_ml::bail!("grpo_rlvr_token_loss received non-finite advantage: {advantage}");
    }
    if !clip_eps.is_finite() || clip_eps < 0.0 {
        hanzo_ml::bail!("grpo_rlvr_token_loss requires finite clip_eps >= 0, got {clip_eps}");
    }
    if !kl_beta.is_finite() || kl_beta < 0.0 {
        hanzo_ml::bail!("grpo_rlvr_token_loss requires finite kl_beta >= 0, got {kl_beta}");
    }

    let logits = if logits_f32.dtype() != DType::F32 {
        logits_f32.to_dtype(DType::F32)?
    } else {
        logits_f32.clone()
    };
    let dev = logits.device();
    let log_probs_all = hanzo_nn::ops::log_softmax(&logits, D::Minus1)?; // [c_len, vocab]
    let ids_col = Tensor::new(target_ids, dev)?.unsqueeze(1)?; // [c_len, 1]
    let cur_lp = log_probs_all.gather(&ids_col, 1)?.squeeze(1)?; // [c_len] F32

    let old_lp = match old_logprobs {
        Some(slice) => {
            if slice.len() != c_len {
                hanzo_ml::bail!(
                    "old_logprobs length {} != target_ids length {c_len}",
                    slice.len()
                );
            }
            Tensor::new(slice, dev)?
        }
        None => cur_lp.detach(),
    };

    let log_ratio = (&cur_lp - &old_lp)?.clamp(-20.0f64, 20.0f64)?;
    let ratio = log_ratio.exp()?; // [c_len]
    let ratio_vals = ratio.detach().to_vec1::<f32>()?;

    let hi = 1.0 + clip_eps;
    let lo = (1.0 - clip_eps).max(0.0);
    let mut unclipped_mask = vec![0.0f32; c_len];
    let mut clipped_const = vec![0.0f32; c_len];
    let mut clipped_count = 0usize;

    for (i, &r_f32) in ratio_vals.iter().enumerate() {
        let r = r_f32 as f64;
        if advantage >= 0.0 {
            if r > hi {
                clipped_count += 1;
                clipped_const[i] = (hi * advantage) as f32;
            } else {
                unclipped_mask[i] = 1.0;
            }
        } else if r < lo {
            clipped_count += 1;
            clipped_const[i] = (lo * advantage) as f32;
        } else {
            unclipped_mask[i] = 1.0;
        }
    }

    let mask_t = Tensor::new(unclipped_mask.as_slice(), dev)?;
    let clipped_const_t = Tensor::new(clipped_const.as_slice(), dev)?;
    let ppo_terms = (((&ratio * (-advantage))? * &mask_t)? - &clipped_const_t)?;
    let ppo_loss = ppo_terms.mean_all()?;
    let ppo_val = ppo_loss.to_scalar::<f32>()? as f64;
    let clip_frac = (clipped_count as f64) / (c_len as f64);

    let mut total = ppo_loss;
    let mut k3_val = 0.0f64;
    if kl_beta > 0.0 {
        if let Some(ref_slice) = ref_logprobs {
            if ref_slice.len() != c_len {
                hanzo_ml::bail!(
                    "ref_logprobs length {} != target_ids length {c_len}",
                    ref_slice.len()
                );
            }
            let ref_lp = Tensor::new(ref_slice, dev)?;
            // Schulman K3 unbiased non-negative KL estimator:
            // d = log pi_ref - log pi_theta; K3 = exp(d) - d - 1 >= 0.
            let delta = (&ref_lp - &cur_lp)?.clamp(-20.0f64, 20.0f64)?;
            let k3_terms = ((delta.exp()? - &delta)? - 1.0f64)?;
            let k3_loss = k3_terms.mean_all()?;
            k3_val = k3_loss.to_scalar::<f32>()? as f64;
            let k3_scaled = (k3_loss * kl_beta)?;
            total = (total + k3_scaled)?;
        }
    }

    Ok((total, ppo_val, k3_val, clip_frac))
}

/// Hyperparameters for group-normalized UI GRPO-RLVR training.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiGrpoConfig {
    pub clip_eps: f64,
    pub kl_beta: f64,
    pub advantage_eps: f64,
}

impl Default for UiGrpoConfig {
    fn default() -> Self {
        Self {
            clip_eps: 0.2,
            kl_beta: 0.04,
            advantage_eps: 1e-6,
        }
    }
}

/// One candidate rollout in a GRPO group for a single GUI prompt + screenshot/video.
pub struct UiGrpoRollout<'a> {
    pub response_text: &'a str,
    pub logits: &'a Tensor,
    pub target_ids: &'a [u32],
    pub old_logprobs: Option<&'a [f32]>,
    pub ref_logprobs: Option<&'a [f32]>,
}

/// Result of scoring and differentiating one GRPO group of UI rollouts.
pub struct UiGrpoGroupOutput {
    pub loss: Tensor,
    pub rewards: Vec<UiRewardBreakdown>,
    pub advantages: Vec<f64>,
    pub mean_reward: f64,
    pub mean_ppo: f64,
    pub mean_k3_kl: f64,
    pub mean_clip_frac: f64,
}

/// Score a group of UI action rollouts against `target`, normalize their advantages across the
/// group, and compute the mean differentiable GRPO-RLVR loss (`PPO-clip + Schulman K3 KL`).
pub fn grpo_ui_group_loss(
    rollouts: &[UiGrpoRollout<'_>],
    target: &UiActionTarget,
    cfg: UiGrpoConfig,
) -> Result<UiGrpoGroupOutput> {
    if rollouts.is_empty() {
        hanzo_ml::bail!("grpo_ui_group_loss requires at least 1 rollout");
    }
    let rewards: Vec<UiRewardBreakdown> = rollouts
        .iter()
        .map(|r| score_ui_response(r.response_text, target))
        .collect();
    let scalar_rewards: Vec<f64> = rewards.iter().map(|b| b.total as f64).collect();
    let advantages = group_normalize_advantages(&scalar_rewards, cfg.advantage_eps);

    let g = rollouts.len() as f64;
    let mut sum_loss: Option<Tensor> = None;
    let mut sum_ppo = 0.0;
    let mut sum_k3 = 0.0;
    let mut sum_clip = 0.0;

    for (rollout, &adv) in rollouts.iter().zip(advantages.iter()) {
        let (l, ppo, k3, cf) = grpo_rlvr_token_loss(
            rollout.logits,
            rollout.target_ids,
            adv,
            rollout.old_logprobs,
            rollout.ref_logprobs,
            cfg.clip_eps,
            cfg.kl_beta,
        )?;
        sum_ppo += ppo;
        sum_k3 += k3;
        sum_clip += cf;
        sum_loss = Some(match sum_loss {
            None => l,
            Some(prev) => (prev + l)?,
        });
    }

    let loss = (sum_loss.unwrap() / g)?;
    let mean_reward = scalar_rewards.iter().sum::<f64>() / g;
    Ok(UiGrpoGroupOutput {
        loss,
        rewards,
        advantages,
        mean_reward,
        mean_ppo: sum_ppo / g,
        mean_k3_kl: sum_k3 / g,
        mean_clip_frac: sum_clip / g,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::{Device, IndexOp, Var};
    use hanzo_nn::{AdamW, Optimizer, ParamsAdamW};

    #[test]
    fn parse_ui_action_handles_click_drag_type_scroll_fences_and_malformed() {
        let click = parse_ui_action(r#"{"act":"click","x":512,"y":300}"#).unwrap();
        assert_eq!(click.act, "click");
        assert_eq!((click.x, click.y), (Some(512.0), Some(300.0)));

        let fenced = parse_ui_action(
            "Sure, clicking submit:\n```json\n{\"act\": \"DRAG\", \"x\": 100, \"y\": 200, \"to_x\": 600, \"to_y\": 200}\n```",
        )
        .unwrap();
        assert_eq!(fenced.act, "drag");
        assert_eq!((fenced.to_x, fenced.to_y), (Some(600.0), Some(200.0)));

        let typed = parse_ui_action(r#"{"act":"type","x":400,"y":120,"text":"Hanzo AI"}"#).unwrap();
        assert_eq!(typed.act, "type");
        assert_eq!(typed.text.as_deref(), Some("Hanzo AI"));

        let scroll = parse_ui_action(r#"{"act":"scroll","x":500,"y":500,"text":"down"}"#).unwrap();
        assert_eq!(scroll.act, "scroll");

        assert!(parse_ui_action("not json at all").is_none());
        assert!(parse_ui_action(r#"{"act":"fly","x":10,"y":10}"#).is_none());
    }

    #[test]
    fn score_ui_action_rewards_schema_action_bbox_center_shaping_drag_iou_and_text() {
        let click_target = UiActionTarget {
            action: "click".into(),
            bbox: Some([200.0, 300.0, 400.0, 400.0]),
            end_bbox: None,
            expected_text: None,
        };
        let exact_center =
            score_ui_response(r#"{"act":"click","x":300,"y":350}"#, &click_target);
        assert!(exact_center.schema_valid && exact_center.inside_bbox);
        assert!((exact_center.schema - 0.15).abs() < 1e-6);
        assert!((exact_center.action - 0.20).abs() < 1e-6);
        assert!((exact_center.spatial - 0.45).abs() < 1e-6);
        assert!((exact_center.total - 1.0).abs() < 1e-6);

        let edge_inside =
            score_ui_response(r#"{"act":"click","x":205,"y":305}"#, &click_target);
        let near_miss =
            score_ui_response(r#"{"act":"click","x":420,"y":350}"#, &click_target);
        let far_miss =
            score_ui_response(r#"{"act":"click","x":950,"y":950}"#, &click_target);
        assert!(edge_inside.inside_bbox && !near_miss.inside_bbox && !far_miss.inside_bbox);
        assert!(exact_center.total > edge_inside.total);
        assert!(edge_inside.total > near_miss.total);
        assert!(near_miss.total > far_miss.total);

        let invalid = score_ui_response("click the button", &click_target);
        assert!(!invalid.schema_valid && invalid.total == 0.0);

        // Drag start + endpoint + IoU verification.
        let drag_target = UiActionTarget {
            action: "drag".into(),
            bbox: Some([100.0, 100.0, 200.0, 200.0]),
            end_bbox: Some([600.0, 500.0, 700.0, 600.0]),
            expected_text: None,
        };
        let good_drag = score_ui_response(
            r#"{"act":"drag","x":150,"y":150,"to_x":650,"to_y":550}"#,
            &drag_target,
        );
        let bad_drag = score_ui_response(
            r#"{"act":"drag","x":150,"y":150,"to_x":160,"to_y":160}"#,
            &drag_target,
        );
        assert!(good_drag.inside_bbox && (good_drag.iou.unwrap() - 1.0).abs() < 1e-5);
        assert!((good_drag.total - 1.0).abs() < 1e-5);
        assert!(good_drag.total > bad_drag.total + 0.20);

        // Type action with normalized text match (+0.20).
        let type_target = UiActionTarget {
            action: "type".into(),
            bbox: Some([100.0, 100.0, 500.0, 160.0]),
            end_bbox: None,
            expected_text: Some("San Francisco, CA".into()),
        };
        let exact_type = score_ui_response(
            r#"{"act":"type","x":300,"y":130,"text":"  san   francisco, ca "}"#,
            &type_target,
        );
        let partial_type = score_ui_response(
            r#"{"act":"type","x":300,"y":130,"text":"San Francisco"}"#,
            &type_target,
        );
        let wrong_type = score_ui_response(
            r#"{"act":"type","x":300,"y":130,"text":"zzzz"}"#,
            &type_target,
        );
        assert!((exact_type.text - 0.20).abs() < 1e-6);
        assert!(exact_type.text > partial_type.text && partial_type.text > wrong_type.text);
    }

    #[test]
    fn grpo_rlvr_token_loss_gradient_signs_ppo_clipping_and_schulman_k3() {
        let dev = Device::Cpu;
        let base_logits =
            Tensor::from_slice(&[0.4f32, -0.2, 1.1, -0.7, 0.0, 0.3], (1, 6), &dev).unwrap();
        let target_ids = [2u32];
        let cur_lp = hanzo_nn::ops::log_softmax(&base_logits, D::Minus1)
            .unwrap()
            .i((0, 2))
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();

        // 1) Positive advantage => dL/dz_target < 0 (reinforces target).
        let z_pos = Var::from_tensor(&base_logits).unwrap();
        let (loss_pos, ppo_pos, k3_pos, cf_pos) = grpo_rlvr_token_loss(
            z_pos.as_tensor(),
            &target_ids,
            1.5,
            Some(&[cur_lp]),
            Some(&[cur_lp]),
            0.2,
            0.04,
        )
        .unwrap();
        assert!((ppo_pos - (-1.5)).abs() < 1e-5);
        assert!(k3_pos.abs() < 1e-6);
        assert_eq!(cf_pos, 0.0);
        let g_pos = loss_pos
            .backward()
            .unwrap()
            .get(z_pos.as_tensor())
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!(g_pos[0][2] < -0.1);

        // 2) Negative advantage => dL/dz_target > 0 (suppresses target) and exact antisymmetry.
        let z_neg = Var::from_tensor(&base_logits).unwrap();
        let (loss_neg, ppo_neg, k3_neg, cf_neg) = grpo_rlvr_token_loss(
            z_neg.as_tensor(),
            &target_ids,
            -1.5,
            Some(&[cur_lp]),
            Some(&[cur_lp]),
            0.2,
            0.04,
        )
        .unwrap();
        assert!((ppo_neg - 1.5).abs() < 1e-5);
        assert!(k3_neg.abs() < 1e-6);
        assert_eq!(cf_neg, 0.0);
        let g_neg = loss_neg
            .backward()
            .unwrap()
            .get(z_neg.as_tensor())
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!(g_neg[0][2] > 0.1);
        for j in 0..6 {
            assert!((g_pos[0][j] + g_neg[0][j]).abs() < 1e-5);
        }

        // 3) PPO upper clip (A > 0, r > 1 + eps) yields exact 0.0 gradient.
        let z_clip = Var::from_tensor(&base_logits).unwrap();
        let (loss_clip, ppo_clip, _, cf_clip) = grpo_rlvr_token_loss(
            z_clip.as_tensor(),
            &target_ids,
            1.5,
            Some(&[cur_lp - 0.5]),
            None,
            0.2,
            0.0,
        )
        .unwrap();
        assert_eq!(cf_clip, 1.0);
        assert!((ppo_clip - (-1.2 * 1.5)).abs() < 1e-5);
        if let Some(g) = loss_clip.backward().unwrap().get(z_clip.as_tensor()) {
            assert!(g.to_vec2::<f32>().unwrap()[0].iter().all(|&v| v.abs() < 1e-7));
        }

        // 4) Schulman K3 KL >= 0 and pulls policy back toward pi_ref from both directions.
        let z_hi = Var::from_tensor(&base_logits).unwrap();
        let (loss_hi, _, k3_hi, _) = grpo_rlvr_token_loss(
            z_hi.as_tensor(),
            &target_ids,
            0.0,
            Some(&[cur_lp]),
            Some(&[cur_lp - 0.4]),
            0.2,
            1.0,
        )
        .unwrap();
        assert!((k3_hi - ((-0.4f64).exp() + 0.4 - 1.0)).abs() < 1e-5);
        let g_hi = loss_hi
            .backward()
            .unwrap()
            .get(z_hi.as_tensor())
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!(g_hi[0][2] > 0.0);

        let z_lo = Var::from_tensor(&base_logits).unwrap();
        let (loss_lo, _, k3_lo, _) = grpo_rlvr_token_loss(
            z_lo.as_tensor(),
            &target_ids,
            0.0,
            Some(&[cur_lp]),
            Some(&[cur_lp + 0.4]),
            0.2,
            1.0,
        )
        .unwrap();
        assert!((k3_lo - ((0.4f64).exp() - 0.4 - 1.0)).abs() < 1e-5);
        let g_lo = loss_lo
            .backward()
            .unwrap()
            .get(z_lo.as_tensor())
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!(g_lo[0][2] < 0.0);
    }

    #[test]
    fn ui_grpo_group_step_decreases_good_click_nll_and_increases_missed_click_nll() {
        let dev = Device::Cpu;
        let target = UiActionTarget {
            action: "click".into(),
            bbox: Some([400.0, 200.0, 600.0, 300.0]),
            end_bbox: None,
            expected_text: None,
        };

        // Two candidate UI action rollouts in one group:
        // Rollout 0: exact click inside bbox (tokens [1, 2, 3]) -> positive advantage.
        // Rollout 1: missed click far outside bbox (tokens [4, 5, 6]) -> negative advantage.
        let logits_var =
            Var::from_tensor(&Tensor::zeros((3, 8), DType::F32, &dev).unwrap()).unwrap();
        let good_ids = [1u32, 2, 3];
        let bad_ids = [4u32, 5, 6];

        let nll_of = |logits: &Tensor, ids: &[u32]| -> f32 {
            let lp = hanzo_nn::ops::log_softmax(logits, D::Minus1).unwrap();
            let col = Tensor::new(ids, &dev).unwrap().unsqueeze(1).unwrap();
            lp.gather(&col, 1)
                .unwrap()
                .squeeze(1)
                .unwrap()
                .neg()
                .unwrap()
                .mean_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };

        let ref_lp_good: Vec<f32> = vec![-(8.0f32.ln()); 3];
        let ref_lp_bad: Vec<f32> = vec![-(8.0f32.ln()); 3];
        let good_nll_before = nll_of(logits_var.as_tensor(), &good_ids);
        let bad_nll_before = nll_of(logits_var.as_tensor(), &bad_ids);

        let mut opt = AdamW::new(
            vec![logits_var.clone()],
            ParamsAdamW {
                lr: 0.15,
                beta1: 0.9,
                beta2: 0.95,
                eps: 1e-8,
                weight_decay: 0.0,
            },
        )
        .unwrap();

        for _ in 0..5 {
            let rollouts = [
                UiGrpoRollout {
                    response_text: r#"{"act":"click","x":500,"y":250}"#,
                    logits: logits_var.as_tensor(),
                    target_ids: &good_ids,
                    old_logprobs: None,
                    ref_logprobs: Some(&ref_lp_good),
                },
                UiGrpoRollout {
                    response_text: r#"{"act":"click","x":50,"y":950}"#,
                    logits: logits_var.as_tensor(),
                    target_ids: &bad_ids,
                    old_logprobs: None,
                    ref_logprobs: Some(&ref_lp_bad),
                },
            ];
            let out = grpo_ui_group_loss(&rollouts, &target, UiGrpoConfig::default()).unwrap();
            assert!(out.advantages[0] > 0.5 && out.advantages[1] < -0.5);
            let grads = out.loss.backward().unwrap();
            opt.step(&grads).unwrap();
        }

        let good_nll_after = nll_of(logits_var.as_tensor(), &good_ids);
        let bad_nll_after = nll_of(logits_var.as_tensor(), &bad_ids);
        assert!(
            good_nll_after < good_nll_before - 0.1,
            "positive-advantage inside-bbox click must decrease NLL: before={good_nll_before}, after={good_nll_after}"
        );
        assert!(
            bad_nll_after > bad_nll_before + 0.1,
            "negative-advantage missed click must increase NLL: before={bad_nll_before}, after={bad_nll_after}"
        );
    }
}
