use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::WgpuError;
use crate::reference::{LoraGradients, Q4Matrix};
use crate::runtime::{ComputeRuntime, WgpuBackendKind};

/// Wire protocol version for typed Zen 8 Open Network compute workers.
pub const PROTOCOL_VERSION: &str = "community-zen8/v1";

/// Device compute tiers participating in the Zen 8 Open Network.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeTier {
    /// Browser WebGPU (`navigator.gpu`) on Safari/iOS WebKit, Chrome, Edge, Firefox.
    Tier0Browser,
    /// Native mobile Metal / Vulkan (`wgpu`).
    Tier1Mobile,
    /// Desktop / laptop integrated or discrete GPU (`wgpu`).
    Tier2Desktop,
    /// Workstation / multi-GPU node (`wgpu`).
    Tier3Workstation,
}

/// Strictly allowlisted workload types accepted by `CommunityTaskExecutor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    InferenceShard,
    LoraStep,
    HmemEmbed,
    VerifierEval,
}

impl TaskKind {
    pub fn parse_strict(raw: &str) -> Result<Self, WgpuError> {
        match raw {
            "inference_shard" => Ok(Self::InferenceShard),
            "lora_step" => Ok(Self::LoraStep),
            "hmem_embed" => Ok(Self::HmemEmbed),
            "verifier_eval" => Ok(Self::VerifierEval),
            other => Err(WgpuError::UnsupportedTaskKind(other.to_string())),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InferenceShard => "inference_shard",
            Self::LoraStep => "lora_step",
            Self::HmemEmbed => "hmem_embed",
            Self::VerifierEval => "verifier_eval",
        }
    }
}

/// Typed `community-zen8/v1` task envelope.
///
/// Arbitrary shell fields (`command`, `shell`) and blind/sealed holdout splits
/// are explicitly modeled so deserialization never silently drops them and the
/// executor fail-closed rejects any policy violation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CommunityTaskRequest {
    pub protocol_version: String,
    pub task_id: String,
    pub kind: String,
    #[serde(default)]
    pub dataset_split: Option<String>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub shell: Option<String>,
    pub payload: TaskPayload,
}

/// Typed workload payload for the 4 allowlisted `community-zen8` tasks.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TaskPayload {
    /// Edge LLM decode shard: RMSNorm -> Q4 GEMV projection.
    InferenceShard {
        hidden: Vec<f32>,
        norm_weight: Vec<f32>,
        eps: f32,
        proj_q4: Q4Matrix,
    },
    /// On-device Tier-0/1/2 LoRA gradient step (`dB`, `dA`).
    LoraStep {
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
        x: Vec<f32>,
        a: Vec<f32>,
        b: Vec<f32>,
        dy: Vec<f32>,
    },
    /// Hierarchical memory (HMEM) embedding projection: `RMSNorm(X @ W)` + L2 unit normalization.
    HmemEmbed {
        rows: usize,
        in_dim: usize,
        embed_dim: usize,
        x: Vec<f32>,
        proj_w: Vec<f32>,
        norm_weight: Vec<f32>,
        eps: f32,
    },
    /// Public-split verifier evaluation via causal SDPA + target cosine/margin score.
    VerifierEval {
        num_heads: usize,
        seq_q: usize,
        seq_kv: usize,
        head_dim: usize,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        reference_out: Vec<f32>,
    },
}

/// Typed outputs emitted inside a `TaskReceipt`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TaskOutput {
    InferenceShard {
        logits: Vec<f32>,
    },
    LoraStep {
        gradients: LoraGradients,
    },
    HmemEmbed {
        embeddings: Vec<f32>,
    },
    VerifierEval {
        attention_out: Vec<f32>,
        max_abs_diff: f32,
        mean_abs_diff: f32,
    },
}

/// Attested execution receipt returned by `CommunityTaskExecutor`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskReceipt {
    pub protocol_version: String,
    pub task_id: String,
    pub kind: TaskKind,
    pub tier: ComputeTier,
    pub backend: WgpuBackendKind,
    pub elements_computed: usize,
    pub output_digest_sha256: String,
    pub shader_digests: Vec<(String, String)>,
    pub output: TaskOutput,
}

/// Fail-closed policy enforcement for `community-zen8/v1` requests.
///
/// Guarantees:
/// - Protocol version must equal `community-zen8/v1`.
/// - Zero arbitrary shell commands (`command`, `shell`, or shell-like `kind`).
/// - Zero access to blind, sealed, or private holdout splits.
/// - Payload variant must match declared `kind`.
pub fn validate_task_policy(req: &CommunityTaskRequest) -> Result<TaskKind, WgpuError> {
    if req.task_id.is_empty()
        || req.task_id.len() > 128
        || !req
            .task_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':'))
    {
        return Err(WgpuError::PolicyViolation {
            task_id: req.task_id.clone(),
            reason: "task_id must be 1..=128 safe ASCII characters".to_string(),
        });
    }

    if req.protocol_version != PROTOCOL_VERSION {
        return Err(WgpuError::PolicyViolation {
            task_id: req.task_id.clone(),
            reason: format!(
                "unsupported protocol_version '{}', expected '{PROTOCOL_VERSION}'",
                req.protocol_version
            ),
        });
    }

    if req.command.is_some() || req.shell.is_some() {
        return Err(WgpuError::PolicyViolation {
            task_id: req.task_id.clone(),
            reason: "arbitrary shell commands are strictly prohibited by community-zen8 policy"
                .to_string(),
        });
    }

    let kind_lower = req.kind.to_ascii_lowercase();
    if matches!(
        kind_lower.as_str(),
        "shell" | "exec" | "bash" | "sh" | "cmd" | "command" | "script" | "eval_code"
    ) {
        return Err(WgpuError::PolicyViolation {
            task_id: req.task_id.clone(),
            reason: format!("shell/exec task kind '{}' is strictly prohibited", req.kind),
        });
    }

    if let Some(split) = &req.dataset_split {
        if is_forbidden_holdout(split) {
            return Err(WgpuError::PolicyViolation {
                task_id: req.task_id.clone(),
                reason: format!(
                    "sealed/blind holdout split '{split}' cannot be dispatched to community workers"
                ),
            });
        }
    }

    if is_forbidden_holdout(&req.task_id) {
        return Err(WgpuError::PolicyViolation {
            task_id: req.task_id.clone(),
            reason: "task_id references a sealed or blind holdout".to_string(),
        });
    }

    let kind = TaskKind::parse_strict(&req.kind)?;

    let payload_matches = matches!(
        (kind, &req.payload),
        (TaskKind::InferenceShard, TaskPayload::InferenceShard { .. })
            | (TaskKind::LoraStep, TaskPayload::LoraStep { .. })
            | (TaskKind::HmemEmbed, TaskPayload::HmemEmbed { .. })
            | (TaskKind::VerifierEval, TaskPayload::VerifierEval { .. })
    );
    if !payload_matches {
        return Err(WgpuError::PolicyViolation {
            task_id: req.task_id.clone(),
            reason: format!(
                "payload variant does not match declared task kind '{}'",
                kind.as_str()
            ),
        });
    }

    Ok(kind)
}

fn is_forbidden_holdout(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("holdout") || lower.contains("blind") || lower.contains("sealed")
}

/// Typed `community-zen8` worker executor backed by `ComputeRuntime` (`wgpu` or CPU reference).
pub struct CommunityTaskExecutor {
    tier: ComputeTier,
    runtime: ComputeRuntime,
}

impl CommunityTaskExecutor {
    pub fn new(tier: ComputeTier, runtime: ComputeRuntime) -> Self {
        Self { tier, runtime }
    }

    /// Create an executor backed by the validated CPU reference runtime (zero GPU usage).
    pub fn cpu_reference(tier: ComputeTier) -> Result<Self, WgpuError> {
        Ok(Self::new(tier, ComputeRuntime::cpu_reference()?))
    }

    pub fn tier(&self) -> ComputeTier {
        self.tier
    }

    pub fn runtime(&self) -> &ComputeRuntime {
        &self.runtime
    }

    /// Enforce `community-zen8` policy fail-closed, execute the typed workload,
    /// and return a SHA-256 attested `TaskReceipt`.
    pub fn execute(&self, req: &CommunityTaskRequest) -> Result<TaskReceipt, WgpuError> {
        let kind = validate_task_policy(req)?;

        let (output, elements_computed, digest_floats): (TaskOutput, usize, Vec<f32>) =
            match &req.payload {
                TaskPayload::InferenceShard {
                    hidden,
                    norm_weight,
                    eps,
                    proj_q4,
                } => {
                    let cols = norm_weight.len();
                    let normed = self.runtime.rmsnorm(hidden, norm_weight, 1, cols, *eps)?;
                    let logits = self.runtime.q4_gemv(proj_q4, &normed)?;
                    let count = logits.len();
                    let flat = logits.clone();
                    (TaskOutput::InferenceShard { logits }, count, flat)
                }
                TaskPayload::LoraStep {
                    batch,
                    in_dim,
                    out_dim,
                    rank,
                    alpha,
                    x,
                    a,
                    b,
                    dy,
                } => {
                    let grads = self
                        .runtime
                        .lora_backward(x, a, b, dy, *batch, *in_dim, *out_dim, *rank, *alpha)?;
                    let count = grads.db.len() + grads.da.len();
                    let mut flat = Vec::with_capacity(count);
                    flat.extend_from_slice(&grads.db);
                    flat.extend_from_slice(&grads.da);
                    (TaskOutput::LoraStep { gradients: grads }, count, flat)
                }
                TaskPayload::HmemEmbed {
                    rows,
                    in_dim,
                    embed_dim,
                    x,
                    proj_w,
                    norm_weight,
                    eps,
                } => {
                    let projected = self
                        .runtime
                        .matmul_f32(x, proj_w, *rows, *embed_dim, *in_dim)?;
                    let mut normed =
                        self.runtime
                            .rmsnorm(&projected, norm_weight, *rows, *embed_dim, *eps)?;
                    for row in 0..*rows {
                        let start = row * *embed_dim;
                        let slice = &mut normed[start..start + *embed_dim];
                        let l2 = slice.iter().map(|v| v * v).sum::<f32>().sqrt();
                        if l2 > 0.0 {
                            for v in slice.iter_mut() {
                                *v /= l2;
                            }
                        }
                    }
                    let count = normed.len();
                    let flat = normed.clone();
                    (TaskOutput::HmemEmbed { embeddings: normed }, count, flat)
                }
                TaskPayload::VerifierEval {
                    num_heads,
                    seq_q,
                    seq_kv,
                    head_dim,
                    q,
                    k,
                    v,
                    reference_out,
                } => {
                    let attention_out = self
                        .runtime
                        .sdpa_causal(q, k, v, *num_heads, *seq_q, *seq_kv, *head_dim, true, 0)?;
                    if reference_out.len() != attention_out.len() {
                        return Err(WgpuError::InvalidDimension {
                            kernel: "verifier_eval",
                            detail: format!(
                                "reference_out length {} != attention_out length {}",
                                reference_out.len(),
                                attention_out.len()
                            ),
                        });
                    }
                    let mut max_abs_diff = 0.0f32;
                    let mut sum_abs_diff = 0.0f32;
                    for (&a, &b) in attention_out.iter().zip(reference_out.iter()) {
                        let diff = (a - b).abs();
                        if diff > max_abs_diff {
                            max_abs_diff = diff;
                        }
                        sum_abs_diff += diff;
                    }
                    let mean_abs_diff = sum_abs_diff / (attention_out.len().max(1) as f32);
                    let count = attention_out.len();
                    let flat = attention_out.clone();
                    (
                        TaskOutput::VerifierEval {
                            attention_out,
                            max_abs_diff,
                            mean_abs_diff,
                        },
                        count,
                        flat,
                    )
                }
            };

        let info = self.runtime.info();
        let output_digest_sha256 =
            compute_output_digest(&req.task_id, kind, info.backend, &digest_floats);

        Ok(TaskReceipt {
            protocol_version: PROTOCOL_VERSION.to_string(),
            task_id: req.task_id.clone(),
            kind,
            tier: self.tier,
            backend: info.backend,
            elements_computed,
            output_digest_sha256,
            shader_digests: info.shader_digests.clone(),
            output,
        })
    }
}

fn compute_output_digest(
    task_id: &str,
    kind: TaskKind,
    backend: WgpuBackendKind,
    floats: &[f32],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(PROTOCOL_VERSION.as_bytes());
    hasher.update(b"|");
    hasher.update(task_id.as_bytes());
    hasher.update(b"|");
    hasher.update(kind.as_str().as_bytes());
    hasher.update(b"|");
    hasher.update(format!("{backend:?}").as_bytes());
    hasher.update(b"|");
    for &f in floats {
        // Canonicalize -0.0 to +0.0 for deterministic cross-platform hashing.
        let canonical = if f == 0.0 { 0.0f32 } else { f };
        hasher.update(canonical.to_le_bytes());
    }
    hex::encode(hasher.finalize())
}
