# Zen 7 standard

Zen 7 is our model family: a 35B-A3B mixture-of-experts architecture with our own changes on top.
One name everywhere: **zen7**. Attribution for the base lives in `LICENSE` and `NOTICE`, and
nowhere else.

## Names

| Where | Name |
|---|---|
| engine `--arch`, loader type, errors | `zen7` |
| `config.json` `model_type` | `zen7` |
| `config.json` `architectures` | `["Zen7ForCausalLM"]` |
| nested configs | `zen7_text`, `zen7_vision` |
| code files in a checkpoint | `zen7_*.py` (`encoding_zen7.py`, `tokenization_zen7.py`, `processing_zen7.py`, `zen7_detector.py`) |
| tokenizer, processor classes | `Zen7Tokenizer`, `Zen7Processor`, `Zen7ChatEncoder`, `Zen7Detector` |
| GGUF `general.architecture` | `zen7` (`zen6` is also read) |
| repos | `zenlm/zen7-*` |

Checkpoints published before this standard carry the base's identifiers in `config.json` and GGUF.
The engine reads them through the same loader (`hanzo-engine/src/legacy.rs`), never prints them,
and `NOTICE` lists them. Convert a checkpoint with `scripts/zen7_convert.py`.

## What Zen 7 adds

- **Identity LoRA**, baked into 76 dense tensors in layers 24-39.
- **v71**: a neutrality LoRA plus a PLE overlay (141 tensors).
- **The loop**, below.
- **Per-expert adapters**: Coder (rank 16) and Cyber (rank 4).
- **Native NVFP4 quantizer** (engine #271), and the GGUF `PQ2_0` / PLE builds.
- **The `zen7` model_type registration** in the engine (#262).

Everything else about the architecture (hyper-connection residual streams, GDN and sparse
attention layers, the per-layer n-gram PLE table) is part of the Zen 7 architecture as published.
This standard makes no claim about who designed it.

## The loop contract

Engine #263, #264, #269. The core span, layers 12-27, re-runs up to 3 passes.

- Four cross-pass mixers before layers 15, 19, 23, 27.
- A per-pass router bias, `pass_bias`, added to the span layers' router logits on passes >= 1.
- Per-pass KV, QSA and GDN state: each pass owns its caches, unless the checkpoint asks for K/V
  sharing (below).
- Weights: `zen7_loop_weights.safetensors`; config: `config.json["zen7_loop"]`
  (`weights_file`, `num_passes`, `core_start`, `core_end`, `mixer_layers`, `pass_bias_shape`).
- Default passes is **1**: no loop, bit-exact with the stock network (`--num-loops`, default 1).
  Requests may ask for fewer passes than the server's cap, never more.
- `auto` is refused. Passes are an explicit count.
- `token_gate` (optional) gates what each pass writes; see below.
- Contrastive decoding across passes (`loop_cd_omega`) is not implemented; a checkpoint that sets
  it non-zero is refused.

### Per-token write gates

Optional. `config.json["zen7_loop"]["token_gate"]` is `{"mode": "scalar"}`, `{"mode": "stream"}`
or `{"mode": "group", "group": G}`, with `G` a divisor of the hidden size. For each pass `p >= 1`
and token `t`, with `s_raw` the exit state of the span on that pass, over `n` streams of `h`
channels:

```text
x = RMSNorm_p(s_raw)                x / rms(x) * (1 + norm_p) per stream
g = sigmoid(w_p . x + b_p)          one value per gated block, the dot over that block
s_p = s_{p-1} + g * (s_raw - s_{p-1})
```

| mode | block a gate reads and writes | `w_p`, `norm_p` | `b_p` |
|---|---|---|---|
| `scalar` | the whole token | `[n, h]` | `[1]` |
| `stream` | one stream | `[n, h]` | `[n]` |
| `group` | `G` consecutive channels of one stream | `[n, h]` | `[n, h / G]` |

The tensors are `zen7_loop.token_gate.<p>.{norm,weight,bias}` (F32) in the loop weights file, for
every `p` in `1..num_passes`; passes beyond the trained ones use the deepest gate. A missing,
misshapen, non-finite or undeclared gate tensor is refused at load. Pass 0 has no gate, so one pass
is unchanged, and without the field a pass writes `s_raw` itself. The next pass enters from `s_p`,
and the convergence measures behind halting compare gated states: a gate near zero reads as
converged.

### Before gate weights are served

No checkpoint ships gates yet. None of the following has been run: the gates are tested on the CPU
alone.

- Early halting (`auto`, adaptive) is disabled when gates exist, or shown safe. Each pass has its
  own gate, so a shut pass-1 gate can halt before an open pass-2 gate, and only the last tokens are
  measured.
- On Metal and on CUDA:
  - gated output against the CPU for BF16, F16 and quantized weights, in all three modes, at 3 and
    9 passes, with prefill below and above 64 tokens;
  - the decode graph against eager, with batched and mixed pass counts;
  - repeated long prefills for determinism (on Metal with and without the synchronize after the
    gate);
  - prefill and decode latency, and peak memory.

### K/V sharing across passes

Opt-in, per checkpoint, in `zen7_loop`. With both fields absent every pass owns a full bank, as
above.

```json
"kv_share": {"window": 128},
"index_reuse": true
```

A query at position `t` on pass `p >= 1`, in an attention layer `l` of the span, takes keys and
values from two parts under one softmax:

- global: pass 0's K/V of layer `l` at positions `<= t`;
- local: pass `p`'s own K/V of layer `l` at positions in `(t - window, t]`.

These are this engine's definitions:

- The two parts are concatenated. A position in both is scored twice, once with each pass's K/V,
  with no merging, gate or re-weighting.
- The current token is in both parts. Both parts are causal.
- The global part is sparse as pass 0 is: every position up to `t` while no more key groups are
  visible than the indexer keeps, else the selected groups and `t`'s open group. The local part is
  always dense.
- `index_reuse: true` ranks with pass 0's indexer queries, so pass `p` runs no indexer. The
  selection is ranked once per forward and layer, from pass 0's queries and compressed keys, and
  every further pass uses it. `index_reuse: false` projects pass `p`'s own queries and ranks pass
  0's compressed keys with them. `index_reuse` without `kv_share` is refused.
- Pass `p` writes no index entries. Its K/V bank of a span attention layer is a sliding cache of at
  most `window` positions, which each sequence carries with it.
- Gated delta-net layers keep independent state per pass.
- `token_gate` reads and mixes exit states only, never K/V. Sharing changes what a later pass
  computes, so the gate sees a different `s_raw`, by the same rule.
- `window` must be at least 1. An unknown key inside `kv_share` is an error.

Memory per extra pass, for `A` span attention layers, `K` K/V heads of width `D`, `I` indexer
width and `b` bytes per element: independent banks hold `A * (2 * K * D + 2 * I) * b` bytes per
token; shared banks hold at most `A * 2 * K * D * b * window` bytes per sequence, whatever its
length.

Not supported yet, and refused: paged attention, the unlimited QSA sliding window, training
attention, and eager batches whose rows are padded or at different positions. A batch whose rows'
pass banks have seen different counts is refused too. A prefix-cache hit is taken as a miss when a
pass bank the request reads does not hold the prefix, or would have to be cut after it slid. Unknown
keys in `zen7_loop` are a load error.

Before a `kv_share` checkpoint is served, run these on Metal, and on CUDA through the job queue,
with paged attention off and the engine revision pinned:

- prefill and decode parity, quantized and BF16;
- prefix-cache hits across changes of pass count;
- concurrent batches;
- speculative rollback;
- a long-context memory check.

None of them has been run.

## Quant variants

| Variant | Repos |
|---|---|
| BF16 | `zen7-35b-a3b` |
| NVFP4 | `zen7-35b-a3b-nvfp4`, `zen7-coder-35b-a3b-nvfp4`, `zen7-cyber-35b-a3b-nvfp4` |
| GGUF, `PQ2_0` (2.125 bpw) and PLE builds | `zen7-35b-a3b-GGUF`, `zen7-mini-35b-a3b-GGUF` |
| MLX 2, 3, 4, 6, 8-bit | `zen7-35b-a3b-mlx-*bit`, `zen7-mini-35b-a3b-mlx-2bit`, `zen7-coder-35b-a3b-mlx-4bit`, `zen7-cyber-35b-a3b-mlx-4bit` |

## Running Zen 7 Across Memory & Hardware Tiers

Zen 7 (`zen7-35b-a3b` and `zen7-mini-35b-a3b`) runs across datacenter GPUs, APUs, consoles, and
memory-constrained machines from a single binary:

- **Full-speed resident (32+ GB GPU / UMA):** Serve `zen7-35b-a3b-nvfp4` (CUDA) or
  `zen7-35b-a3b-mlx-4bit` (Metal) with multi-shard FP8 PLE mmap sharing and DFlash 2 speculative
  decode.
- **16–24 GB UMA (Vulkan RDNA 2 `GFX1013` / RDNA 3.5 / Xe2 APUs):** Serve `zen7-mini-35b-a3b-GGUF`
  (native 17-word `PQ2_0` MoE + `Q4_K`/`Q6_K`/`Q8_0` dense layers + demand-paged `Q8_0` PLE).
  The engine automatically enables `Int8` KV caching on `<= 16.5 GiB` Vulkan devices, drops
  uploaded weight pages from OS page cache (`MADV_DONTNEED`), batches PLE page hints
  (`MADV_WILLNEED`), caches compiled Vulkan pipelines on disk, and caps `GFX1013` prefill chunks
  at 1024 tokens.
- **Extreme low-memory (2–8 GB RAM):** Pass `--mem-budget 512M --no-page-cache` (or `256M`/`2G`)
  to stream routed MoE expert banks concurrently from NVMe under a strict LRU budget while keeping
  the 10.73 GiB PLE table demand-paged with zero page-cache growth.

## Attribution

Apache-2.0 section 4 for the base: `LICENSE` verbatim in every repository and directory that ships
weights, a statement that the files were changed, and `NOTICE`. Modified code files carry
`# Modified by Hanzo AI, Inc. and Zoo Labs Foundation. Original distributed under Apache-2.0.`
as their first line. No card, config, class, file name or doc outside `LICENSE` and `NOTICE`
names the base; `hanzo-engine/tests/zen7_names.rs` enforces it for this repository.

## Future

`model_type` and `architectures` in published `config.json` files stay as they are today. They are
interop identifiers, like `LlamaForCausalLM`: stock vLLM and transformers choose the model class
from them, so changing them now breaks every user of those projects.

1. Register Zen 7 upstream in vLLM and in transformers.
2. Release versions of both that load `zen7` / `Zen7ForCausalLM`.
3. Flip the configs: `scripts/zen7_convert.py SRC DST --flip-config`. The engine already reads both.

Until step 3, the `zen7_*.py` code files and `Zen7*` classes (`--rename-code`) are published only
once vLLM is shown to load them through `auto_map`.
