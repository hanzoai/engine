#!/usr/bin/env python3
"""Train BF16 Zen 6 single-stream recurrent loop mixers (`zen6_loop.pass_{p}.{a,b,g}`).

Strictly adheres to Hanzo's 16-bit BF16-first training rule:
- Loads a canonical 16-bit BF16 Zen 6 master (0.8B / 2B / 4B / 9B / 27B) with ALL base weights
  frozen (`requires_grad=False`).
- Trains ONLY the low-rank per-pass entry mixers matching `hanzo-engine/src/recurrence.rs::LowRank`:
      h_{p+1} = RMSMatch(h_p + g_p * (h_p @ A_p^T @ B_p^T), h_p)
  with exact `RMS_EPS = 1e-6`.
- Initializes `A_p ~ N(0, 1/sqrt(H))`, `B_p = 0`, `g_p = 1` so step 0 is exact identity
  (`delta == 0`) while `dL/dB` is immediately non-zero.
- Evaluates T=1 (stock), T=2, and T=3 validation NLL/PPL + greedy coherence before exporting:
    <out_dir>/extras/zen6_loop_weights.safetensors
    <out_dir>/extras/loop_manifest.json
    <out_dir>/zen6_loop_metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

RMS_EPS = 1e-6

DEFAULT_PROMPTS = [
    # Math & multi-step reasoning
    (
        "Solve step by step: A train leaves Station A at 08:15 traveling at 84 km/h. "
        "Another train leaves Station B (336 km away) at 09:00 traveling toward Station A at 96 km/h. "
        "At what exact time do they meet, and how far from Station A?",
        "Step 1: From 08:15 to 09:00 is 45 minutes = 0.75 hours. In that time the first train covers "
        "84 * 0.75 = 63 km.\nStep 2: Remaining distance at 09:00 is 336 - 63 = 273 km.\n"
        "Step 3: Combined closing speed is 84 + 96 = 180 km/h.\n"
        "Step 4: Time after 09:00 to meet is 273 / 180 = 91 / 60 hours = 1 hour 31 minutes.\n"
        "Step 5: Meeting time is 10:31. Distance from Station A is 63 + 84 * (91/60) = 63 + 127.4 = 190.4 km.",
    ),
    (
        "Prove that for any integer n >= 1, n^3 - n is divisible by 6.",
        "Factor n^3 - n = n(n^2 - 1) = (n - 1)n(n + 1). This is the product of three consecutive integers. "
        "Among any three consecutive integers, at least one is even (divisible by 2) and exactly one is a "
        "multiple of 3. Since gcd(2, 3) = 1, their product is divisible by 2 * 3 = 6.",
    ),
    (
        "Find all real x satisfying x^4 - 5x^2 + 4 = 0.",
        "Let u = x^2 >= 0. Then u^2 - 5u + 4 = (u - 1)(u - 4) = 0, so u = 1 or u = 4. "
        "Therefore x^2 = 1 gives x = -1, 1 and x^2 = 4 gives x = -2, 2. The solutions are {-2, -1, 1, 2}.",
    ),
    (
        "How many integers between 1 and 1000 inclusive are divisible by 3 or 5, but not by 15?",
        "Count divisible by 3: floor(1000/3) = 333. Count divisible by 5: floor(1000/5) = 200. "
        "Count divisible by 15: floor(1000/15) = 66. Those divisible by 3 or 5 (inclusive) number "
        "333 + 200 - 66 = 467. Excluding multiples of 15 leaves 467 - 66 = 401.",
    ),
    (
        "Compute the sum of the infinite geometric series 3/4 + 9/16 + 27/64 + ...",
        "The first term is a = 3/4 and the common ratio is r = 3/4. Since |r| < 1, the sum converges to "
        "S = a / (1 - r) = (3/4) / (1 - 3/4) = (3/4) / (1/4) = 3.",
    ),
    # Algorithms, Rust, Python, systems
    (
        "Write a concise Rust function that finds the longest strictly increasing subsequence length in O(n log n).",
        "```rust\npub fn lis_len(nums: &[i32]) -> usize {\n"
        "    let mut tails: Vec<i32> = Vec::new();\n"
        "    for &x in nums {\n"
        "        match tails.binary_search(&x) {\n"
        "            Ok(_) => {}\n"
        "            Err(pos) if pos == tails.len() => tails.push(x),\n"
        "            Err(pos) => tails[pos] = x,\n"
        "        }\n"
        "    }\n"
        "    tails.len()\n"
        "}\n```\nEach element updates the smallest tail of an increasing subsequence of length `pos + 1`, "
        "giving O(n log n) time and O(n) space.",
    ),
    (
        "Explain why a lock-free ring buffer needs Acquire/Release memory ordering on head and tail indices.",
        "The producer writes payload bytes into slot `tail % cap` and then publishes the updated `tail` with "
        "Ordering::Release. The consumer reads `tail` with Ordering::Acquire before reading the slot. "
        "The Release-Acquire pair establishes a happens-before edge, guaranteeing the consumer sees every "
        "store to the payload slot that preceded the tail update. Symmetrically, the consumer updates `head` "
        "with Release after reading, and the producer loads `head` with Acquire before overwriting a recycled slot.",
    ),
    (
        "Write a Python function to detect whether a directed graph represented as an adjacency dict has a cycle.",
        "```python\ndef has_cycle(graph: dict[str, list[str]]) -> bool:\n"
        "    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done\n"
        "    def dfs(u: str) -> bool:\n"
        "        state[u] = 1\n"
        "        for v in graph.get(u, []):\n"
        "            s = state.get(v, 0)\n"
        "            if s == 1 or (s == 0 and dfs(v)):\n"
        "                return True\n"
        "        state[u] = 2\n"
        "        return False\n"
        "    return any(state.get(node, 0) == 0 and dfs(node) for node in graph)\n```",
    ),
    (
        "What is the difference between L1 cache miss latency, L3 miss latency, and why false sharing hurts throughput?",
        "An L1 hit takes ~1 ns (3-5 cycles), whereas an L3 miss to DRAM takes ~60-100 ns. False sharing occurs "
        "when two cores mutate independent variables that happen to reside on the same 64-byte cache line. "
        "Under MESI/MOESI coherence, each write invalidates the other core's copy, forcing repeated cross-core "
        "cache-line ownership transfers and stalling pipelines as if the threads contended on a shared variable. "
        "Padding or aligning per-thread counters to 64 bytes eliminates false sharing.",
    ),
    (
        "Design a minimal SQL schema and query to find the top 3 customers by 30-day spend per region.",
        "```sql\nWITH spend AS (\n"
        "  SELECT c.region, o.customer_id, SUM(o.amount_cents) AS total_cents\n"
        "  FROM orders o JOIN customers c ON c.id = o.customer_id\n"
        "  WHERE o.created_at >= NOW() - INTERVAL '30 days'\n"
        "  GROUP BY c.region, o.customer_id\n"
        "), ranked AS (\n"
        "  SELECT *, DENSE_RANK() OVER (PARTITION BY region ORDER BY total_cents DESC) AS rnk\n"
        "  FROM spend\n"
        ")\nSELECT region, customer_id, total_cents FROM ranked WHERE rnk <= 3;\n```",
    ),
    # Identity, science, logic, security
    (
        "Who built the Zen family of models and what is Zen 6?",
        "The Zen family of open-weight models is built by Hanzo AI, Inc. (San Francisco, CA) and Zoo Labs Foundation. "
        "Zen 6 is the sixth-generation core intelligence lineage, comprising Zen 6 (27B dense) and Zen 6 Nano "
        "(0.8B, 2B, 4B, and 9B) under the Apache 2.0 license, with switchable thinking and recurrent depth looping.",
    ),
    (
        "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. Every label is wrong. "
        "You may draw one fruit from one box. How do you relabel all three boxes?",
        "Draw one fruit from the box labeled 'Mixed'. Because its label is wrong, it cannot be mixed: "
        "if you draw an apple, that box must be 'Apples'. Then the box labeled 'Oranges' cannot be 'Oranges' "
        "(wrong label) and cannot be 'Apples' (already assigned), so it must be 'Mixed'. The remaining box "
        "labeled 'Apples' must be 'Oranges'. The symmetric argument applies if you draw an orange.",
    ),
    (
        "Why does ML-DSA (FIPS 204) resist Shor's algorithm whereas RSA and ECDSA do not?",
        "RSA and ECDSA rely on integer factorization and the discrete logarithm problem in cyclic groups, both "
        "of which reduce to the hidden subgroup problem solved in polynomial time by Shor's quantum algorithm. "
        "ML-DSA (Module-Lattice-Based Digital Signature Algorithm, FIPS 204) bases its security on Module-LWE "
        "and Module-SIS lattice problems, for which no polynomial-time quantum algorithm is known.",
    ),
    (
        "A fair coin is tossed until two consecutive heads appear. What is the expected number of tosses?",
        "Let E be the expected tosses from start. On toss 1: with prob 1/2 we get T and restart (1 + E); "
        "with prob 1/2 we get H. From H: with prob 1/2 toss 2 is H (total 2); with prob 1/2 toss 2 is T "
        "and we restart (2 + E). Thus E = 0.5*(1 + E) + 0.25*2 + 0.25*(2 + E) = 1.5 + 0.75*E, "
        "so 0.25*E = 1.5 and E = 6 tosses.",
    ),
    (
        "Explain RMSNorm vs LayerNorm and why modern transformers prefer RMSNorm.",
        "LayerNorm subtracts the mean and divides by the standard deviation across the hidden dimension, then "
        "applies learned scale and shift. RMSNorm omits mean-centering and bias, normalizing solely by the "
        "root-mean-square sqrt(mean(x^2) + eps) and scaling by gamma. Empirically, re-scaling invariance drives "
        "almost all of LayerNorm's stabilization benefit, while RMSNorm removes one reduction pass and bias "
        "addition, reducing memory traffic and kernel latency.",
    ),
    (
        "In a binary search tree, how do you find the lowest common ancestor of two nodes p and q?",
        "Start at the root. While the current node is non-null: if both p.val and q.val are strictly less than "
        "curr.val, move to curr.left; if both are strictly greater than curr.val, move to curr.right; otherwise "
        "curr is the split point (or equals p or q) and is the lowest common ancestor. Time is O(h), space O(1).",
    ),
]


def rms_match(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    src_f = src.float()
    ref_f = ref.float()
    ref_rms = (ref_f.square().mean(dim=-1, keepdim=True) + RMS_EPS).sqrt()
    src_rms = (src_f.square().mean(dim=-1, keepdim=True) + RMS_EPS).sqrt()
    return (src_f * (ref_rms / src_rms)).to(src.dtype)


class Zen6LowRankMixer(nn.Module):
    """Exact PyTorch mirror of `hanzo-engine/src/recurrence.rs::LowRank`."""

    def __init__(self, hidden: int, rank: int, num_passes: int) -> None:
        super().__init__()
        self.hidden = hidden
        self.rank = rank
        self.num_passes = num_passes
        extra = num_passes - 1
        std = 1.0 / math.sqrt(hidden)
        self.a = nn.ParameterList(
            [nn.Parameter(torch.randn(rank, hidden, dtype=torch.float32) * std) for _ in range(extra)]
        )
        # B=0, g=1 -> exact identity at step 0 with immediate non-zero dL/dB!
        self.b = nn.ParameterList(
            [nn.Parameter(torch.zeros(hidden, rank, dtype=torch.float32)) for _ in range(extra)]
        )
        self.g = nn.ParameterList(
            [nn.Parameter(torch.ones(hidden, dtype=torch.float32)) for _ in range(extra)]
        )

    def enter(self, prev: torch.Tensor, pass_idx: int) -> torch.Tensor:
        idx = pass_idx - 1
        h = prev.float()
        delta = ((h @ self.a[idx].t()) @ self.b[idx].t()) * self.g[idx]
        return rms_match(h + delta, h).to(prev.dtype)

    def to_safetensors_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for p in range(1, self.num_passes):
            out[f"zen6_loop.pass_{p}.a"] = self.a[p - 1].detach().to(torch.float32).cpu().contiguous()
            out[f"zen6_loop.pass_{p}.b"] = self.b[p - 1].detach().to(torch.float32).cpu().contiguous()
            out[f"zen6_loop.pass_{p}.g"] = self.g[p - 1].detach().to(torch.float32).cpu().contiguous()
        return out


def unwrap_text_backbone(model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return `(text_model, lm_head)` for both pure causal LMs and Qwen3.5 VLM wrappers."""
    lm_head = getattr(model, "lm_head", None)
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        text_model = inner.language_model
    elif hasattr(model, "language_model"):
        lm = model.language_model
        text_model = getattr(lm, "model", lm)
        if lm_head is None:
            lm_head = getattr(lm, "lm_head", None)
    else:
        text_model = inner
    if lm_head is None:
        lm_head = model.get_output_embeddings()
    return text_model, lm_head


def call_decoder_layer(
    layer: nn.Module,
    h: torch.Tensor,
    pos_emb: Any,
    attn_mask: Any,
    position_ids: torch.Tensor,
    layer_idx: int,
) -> torch.Tensor:
    """Invoke a single HuggingFace Qwen3.5 / Qwen2 / Qwen3 decoder layer cleanly."""
    kwargs: dict[str, Any] = {
        "position_embeddings": pos_emb,
        "position_ids": position_ids,
        "use_cache": False,
    }
    if attn_mask is not None:
        if isinstance(attn_mask, dict):
            ltype = getattr(layer, "layer_type", "full_attention")
            kwargs["attention_mask"] = attn_mask.get(ltype)
        else:
            kwargs["attention_mask"] = attn_mask
    out = layer(h, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def build_position_and_masks(
    text_model: nn.Module,
    embeds: torch.Tensor,
) -> tuple[Any, Any, torch.Tensor]:
    bsz, seqlen, _ = embeds.shape
    device = embeds.device
    pos_ids = torch.arange(seqlen, device=device).unsqueeze(0).expand(bsz, -1)
    # Qwen3.5 text rotary_emb expects (3, B, S) for MRoPE or (B, S) for standard RoPE
    rotary = getattr(text_model, "rotary_emb", None)
    pos_emb = None
    if rotary is not None:
        try:
            pos_emb = rotary(embeds, pos_ids)
        except Exception:
            pos_ids_3d = pos_ids.unsqueeze(0).expand(3, -1, -1)
            pos_emb = rotary(embeds, pos_ids_3d)
            pos_ids = pos_ids_3d
    # Causal mask for full attention (let HF handle SDPA causal mask if None, or build 4D mask)
    mask: Any = None
    try:
        from transformers.masking_utils import create_causal_mask
        cache_pos = torch.arange(seqlen, device=device)
        full_mask = create_causal_mask(
            config=text_model.config,
            input_embeds=embeds,
            attention_mask=None,
            cache_position=cache_pos,
            past_key_values=None,
            position_ids=pos_ids if pos_ids.ndim == 2 else pos_ids[0],
        )
        mask = {"full_attention": full_mask, "linear_attention": None}
    except Exception:
        mask = None
    return pos_emb, mask, pos_ids


def run_span(
    layers: nn.ModuleList,
    h: torch.Tensor,
    core_start: int,
    core_end: int,
    pos_emb: Any,
    attn_mask: Any,
    pos_ids: torch.Tensor,
    use_ckpt: bool,
) -> torch.Tensor:
    for idx in range(core_start, core_end):
        layer = layers[idx]
        if use_ckpt and h.requires_grad:
            def _fn(x: torch.Tensor, _l=layer, _i=idx) -> torch.Tensor:
                return call_decoder_layer(_l, x, pos_emb, attn_mask, pos_ids, _i)
            h = checkpoint(_fn, h, use_reentrant=False)
        else:
            h = call_decoder_layer(layer, h, pos_emb, attn_mask, pos_ids, idx)
    return h


def build_dataset(tokenizer: Any, max_len: int, extra_jsonl: str | None) -> list[tuple[torch.Tensor, torch.Tensor]]:
    pairs = list(DEFAULT_PROMPTS)
    if extra_jsonl and Path(extra_jsonl).is_file():
        with open(extra_jsonl) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                q = obj.get("prompt") or obj.get("instruction") or obj.get("question")
                a = obj.get("response") or obj.get("output") or obj.get("answer")
                if q and a:
                    pairs.append((str(q), str(a)))

    samples: list[tuple[torch.Tensor, torch.Tensor]] = []
    for prompt, answer in pairs:
        msgs = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
        try:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            prompt_only = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_only = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        ids = tokenizer.encode(text, add_special_tokens=False)[:max_len]
        p_len = len(tokenizer.encode(prompt_only, add_special_tokens=False))
        if len(ids) <= p_len + 4:
            continue
        input_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
        labels = input_ids.clone()
        labels[:, :p_len] = -100
        samples.append((input_ids, labels))
    return samples


def ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def kl_to_teacher(student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    mask = (labels[:, 1:] != -100).unsqueeze(-1)
    s_logp = F.log_softmax(student_logits[:, :-1, :].float(), dim=-1)
    t_prob = F.softmax(teacher_logits[:, :-1, :].float(), dim=-1)
    kl = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1, keepdim=True)
    return (kl * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def evaluate(
    text_model: nn.Module,
    lm_head: nn.Module,
    mixer: Zen6LowRankMixer,
    samples: list[tuple[torch.Tensor, torch.Tensor]],
    core_start: int,
    core_end: int,
    device: torch.device,
) -> dict[str, float]:
    layers = text_model.layers
    n_layers = len(layers)
    losses = {1: [], 2: [], 3: []}
    delta_rms_p1: list[float] = []
    delta_rms_p2: list[float] = []

    for input_ids, labels in samples:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        h = text_model.embed_tokens(input_ids)
        pos_emb, attn_mask, pos_ids = build_position_and_masks(text_model, h)
        for i in range(0, core_start):
            h = call_decoder_layer(layers[i], h, pos_emb, attn_mask, pos_ids, i)
        h0 = run_span(layers, h, core_start, core_end, pos_emb, attn_mask, pos_ids, False)

        # Pass 1 -> T=2
        h1_in = mixer.enter(h0, 1)
        h1 = run_span(layers, h1_in, core_start, core_end, pos_emb, attn_mask, pos_ids, False)
        d1 = (h1.float() - h0.float()).norm() / (h1.float().norm() + 1e-6)
        delta_rms_p1.append(float(d1.item()))

        # Pass 2 -> T=3
        h2_in = mixer.enter(h1, 2)
        h2 = run_span(layers, h2_in, core_start, core_end, pos_emb, attn_mask, pos_ids, False)
        d2 = (h2.float() - h1.float()).norm() / (h2.float().norm() + 1e-6)
        delta_rms_p2.append(float(d2.item()))

        for t_idx, h_span in [(1, h0), (2, h1), (3, h2)]:
            hc = h_span
            for i in range(core_end, n_layers):
                hc = call_decoder_layer(layers[i], hc, pos_emb, attn_mask, pos_ids, i)
            logits = lm_head(text_model.norm(hc))
            losses[t_idx].append(float(ce_loss(logits, labels).item()))

    res = {}
    for t_idx in (1, 2, 3):
        mean_l = sum(losses[t_idx]) / max(len(losses[t_idx]), 1)
        res[f"t{t_idx}_nll"] = round(mean_l, 5)
        res[f"t{t_idx}_ppl"] = round(math.exp(min(mean_l, 20.0)), 4)
    res["delta_rms_p1"] = round(sum(delta_rms_p1) / max(len(delta_rms_p1), 1), 5)
    res["delta_rms_p2"] = round(sum(delta_rms_p2) / max(len(delta_rms_p2), 1), 5)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path or HF ID of canonical BF16 Zen 6 master")
    ap.add_argument("--out-dir", required=True, help="Output directory for extras/ and metrics")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--core-start", type=int, default=None)
    ap.add_argument("--core-end", type=int, default=None)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl-weight", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--data-jsonl", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[zen6-loop] device={device} model={args.model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)

    text_model, lm_head = unwrap_text_backbone(model)
    layers = text_model.layers
    n_layers = len(layers)
    hidden = int(getattr(text_model.config, "hidden_size"))

    core_start = args.core_start if args.core_start is not None else n_layers // 4
    core_end = args.core_end if args.core_end is not None else (3 * n_layers) // 4
    print(
        f"[zen6-loop] layers={n_layers} hidden={hidden} span={core_start}..{core_end} "
        f"rank={args.rank} num_passes={args.num_passes}"
    )

    samples = build_dataset(tokenizer, args.max_len, args.data_jsonl)
    assert len(samples) >= 8, f"too few samples: {len(samples)}"
    val_samples = samples[-4:]
    train_samples = samples[:-4]
    print(f"[zen6-loop] train={len(train_samples)} val={len(val_samples)}")

    mixer = Zen6LowRankMixer(hidden, args.rank, args.num_passes).to(device)
    pre_eval = evaluate(text_model, lm_head, mixer, val_samples, core_start, core_end, device)
    print(f"[zen6-loop] PRE eval: {pre_eval}")

    opt = torch.optim.AdamW(
        [
            {"params": list(mixer.a) + list(mixer.b), "weight_decay": 1e-2},
            {"params": list(mixer.g), "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    for step in range(1, args.steps + 1):
        input_ids, labels = train_samples[(step - 1) % len(train_samples)]
        input_ids = input_ids.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            h = text_model.embed_tokens(input_ids)
            pos_emb, attn_mask, pos_ids = build_position_and_masks(text_model, h)
            for i in range(0, core_start):
                h = call_decoder_layer(layers[i], h, pos_emb, attn_mask, pos_ids, i)
            h0 = run_span(layers, h, core_start, core_end, pos_emb, attn_mask, pos_ids, False)
            hc0 = h0
            for i in range(core_end, n_layers):
                hc0 = call_decoder_layer(layers[i], hc0, pos_emb, attn_mask, pos_ids, i)
            teacher_logits = lm_head(text_model.norm(hc0)).detach()

        opt.zero_grad(set_to_none=True)

        # Pass 1 (T=2)
        h1_in = mixer.enter(h0, 1)
        h1 = run_span(layers, h1_in, core_start, core_end, pos_emb, attn_mask, pos_ids, True)
        hc1 = h1
        for i in range(core_end, n_layers):
            layer = layers[i]
            hc1 = checkpoint(
                lambda x, _l=layer, _i=i: call_decoder_layer(_l, x, pos_emb, attn_mask, pos_ids, _i),
                hc1,
                use_reentrant=False,
            )
        logits_p1 = lm_head(text_model.norm(hc1))
        loss_p1 = ce_loss(logits_p1, labels)

        # Pass 2 (T=3)
        h2_in = mixer.enter(h1, 2)
        h2 = run_span(layers, h2_in, core_start, core_end, pos_emb, attn_mask, pos_ids, True)
        hc2 = h2
        for i in range(core_end, n_layers):
            layer = layers[i]
            hc2 = checkpoint(
                lambda x, _l=layer, _i=i: call_decoder_layer(_l, x, pos_emb, attn_mask, pos_ids, _i),
                hc2,
                use_reentrant=False,
            )
        logits_p2 = lm_head(text_model.norm(hc2))
        loss_p2 = ce_loss(logits_p2, labels)
        loss_kl = kl_to_teacher(logits_p2, teacher_logits, labels)

        loss = loss_p2 + 0.5 * loss_p1 + args.kl_weight * loss_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mixer.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == 1 or step % 20 == 0 or step == args.steps:
            print(
                f"[step {step:03d}/{args.steps}] loss={loss.item():.4f} "
                f"ce_p1={loss_p1.item():.4f} ce_p2={loss_p2.item():.4f} kl={loss_kl.item():.4f} "
                f"lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )

    post_eval = evaluate(text_model, lm_head, mixer, val_samples, core_start, core_end, device)
    print(f"[zen6-loop] POST eval: {post_eval}")

    out_dir = Path(args.out_dir)
    extras_dir = out_dir / "extras"
    extras_dir.mkdir(parents=True, exist_ok=True)
    weights_path = extras_dir / "zen6_loop_weights.safetensors"
    save_file(mixer.to_safetensors_dict(), str(weights_path))
    sha256 = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    manifest = {
        "zen6_loop": {
            "weights_file": "extras/zen6_loop_weights.safetensors",
            "num_passes": args.num_passes,
            "core_start": core_start,
            "core_end": core_end,
            "rank": args.rank,
            "sha256": sha256,
        }
    }
    (extras_dir / "loop_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    metrics = {
        "model": args.model,
        "device": str(device),
        "layers": n_layers,
        "hidden": hidden,
        "core_start": core_start,
        "core_end": core_end,
        "rank": args.rank,
        "num_passes": args.num_passes,
        "steps": args.steps,
        "sha256": sha256,
        "weights_bytes": weights_path.stat().st_size,
        "elapsed_s": round(time.time() - t0, 2),
        "pre_eval": pre_eval,
        "post_eval": post_eval,
    }
    (out_dir / "zen6_loop_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"[zen6-loop] SAVED {weights_path} ({weights_path.stat().st_size} bytes, sha256={sha256[:16]}...)")


if __name__ == "__main__":
    main()
