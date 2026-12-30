---
title: NPU executors (AMD XDNA / XDNA2, OpenVINO, CIX)
description: Fixed-shape embedding and hybrid matrix offload on AMD XDNA/XDNA2 NPUs, OpenVINO, and CIX NPUs.
---

# NPU Executors

NPU executors let the Hanzo engine serve `/v1/embeddings` from accelerator graphs compiled for vendor NPUs, with a common `GraphExecutor` trait so other NPUs can plug in later.

## Trait: `GraphExecutor`

`hanzo-engine/src/npu/executor.rs` defines:

- `name()` — canonical executor kind string used in manifests (`cix-zhouyi`, `mock`).
- `tier()` — execution tier/level (mirrored conceptually from mnemos-embedkit adapters).
- `probe() -> ProbeStatus` — cheap, side-effect-free availability check.
- `is_reentrant()` — true only if concurrent `run` calls are safe; otherwise the engine serializes through one lock.
- `load(&GraphBundle)` — load compiled graph buckets.
- `shapes() -> &[BucketSpec]` — compiled `(batch, seq, hidden_dim, file_name)` buckets.
- `run(input_ids, attention_mask, bucket) -> Vec<f32>` — return `[batch, seq, hidden]` last hidden states.
- `close()` — release runtime context.

`NpuEmbeddingModel` tokenizes with the engine tokenizer, selects the smallest fitting bucket, pads while honoring the attention mask, runs the executor, applies masked mean pooling, optionally L2-normalizes, and runs a startup cosine self-check.

## Building a model from a directory

`hanzo_engine::npu::build_model_from_dir(model_dir)` reads `<model_dir>/npu-manifest.toml`, resolves the executor named by the manifest (probing it first; if the probe fails, return an error that names the executor and the probe reason), loads the tokenizer from `tokenizer_path`, loads the graph bundle into the executor, and runs the startup self-check when a reference is present.

The `cix-zhouyi` executor requires the `cix-npu` cargo feature (`cargo build --features cix-npu`) and the vendor runtime library specified by `HANZO_NPU_CIX_LIB` or the system loader.

## Manifest

Model directories include `npu-manifest.toml`:

```toml
model_id = "example-npu-model"
tokenizer_path = "tokenizer.json"
normalize = true
executor = "cix-zhouyi"
numerics = "cix-zhouyi-v3-w8a8"
hidden_dim = 768
max_seq_len = 512

[[graphs]]
batch = 1
seq = 8
dtype = "f16"
file_name = "graph_1_8.cix"

[[graphs]]
batch = 1
seq = 512
dtype = "f16"
file_name = "graph_1_512.cix"

[self_check]
sentence = "reference sentence"
expected = [0.1, 0.2, 0.3, 0.4]
cosine_gate = 0.98
```

Fields:

- Required: `model_id`, `tokenizer_path`, `executor`, `numerics`, `graphs`, `hidden_dim`.
- Optional with defaults: `normalize` defaults true; `max_seq_len` defaults 512; `pooling` is optional (set `"graph"` when the compiled graph returns a pooled vector per row, otherwise masked mean pooling is applied to per-token states); `self_check` is optional.
- `max_seq_len` must be less than or equal to the largest compiled sequence bucket.
- `self_check.cosine_gate` must be in `(0, 1]`.

## Adding Another Platform

Implement `GraphExecutor` behind a cargo feature:

1. Load the vendor runtime at runtime via `dlopen`/`libloading`; no link-time dependency.
2. Define `#[repr(C)]` tensor/job structs matching the vendor ABI.
3. Implement `probe()` to return `Unavailable` with a clear reason when the vendor library is missing.
4. Implement `run()` with a 5-second job timeout.
5. Add unit tests that do not require hardware (struct sizes, missing-library errors, probe false).
6. Add an `#[ignore]` hardware test documented here.
7. Register the executor kind string in `hanzo-engine/src/npu/model.rs:create_executor`.

## OpenVINO (Intel NPU, iGPU, CPU)

Build with `--features openvino-npu`; the OpenVINO C library is found at run time (`LD_LIBRARY_PATH` or `OPENVINO_INSTALL_DIR`).
Export a graph with `scripts/export_openvino_embedding.py MODEL.onnx TOKENIZER.json OUT_DIR --seq 128`.
One model directory holds one fixed shape; `HANZO_NPU_OV_DEVICE` selects the device (default `NPU`).

## AMD XDNA (hybrid)

Build with `--features xdna-npu`. The `xdna` executor runs XLM-RoBERTa encoders such as BGE-M3: the four weight multiplications of each layer run on the NPU, and embeddings, attention, normalization and activation run on the CPU. Inputs and weights are rounded to bf16 and products accumulate in f32.

One kernel source, mlir-aie's `whole_array` matrix multiply, is compiled for either generation, and compiling needs no NPU:

- XDNA1 (Phoenix, Hawk Point): `scripts/xdna/build_kernels.py MLIR_AIE_CHECKOUT OUT --dev npu`
- XDNA2 (Strix, Strix Halo, Krackan): the same with `--dev npu2`; `--bfp16` selects block floating point.

XDNA1 has been checked on hardware. The XDNA2 kernels compile but have not run on an XDNA2 device.

The engine reaches XRT through a small C bridge loaded at run time:

    # Ubuntu 24.04 prerequisites: sudo apt install g++ uuid-dev libxrt2 libxrt-npu2 libxrt-dev libxrt-utils libxrt-utils-npu
    g++ -std=c++17 -O2 -fPIC -shared scripts/xdna/xrt_shim.cpp -o libhanzo_xdna.so -lxrt_coreutil

Set `HANZO_NPU_XDNA_LIB` to its path. The user needs access to `/dev/accel/accel0` and a locked-memory limit above the size of the bf16 weights (about 600 MB for BGE-M3).

The model directory holds `config.json`, `tokenizer.json`, `model.safetensors` or `pytorch_model.bin`, and the kernel directory. Every `[[graphs]]` entry names the same `kernels.json`; its `batch` and `seq` only bound a request, because the tokens of a batch are packed without padding. Use `executor = "xdna"`, `pooling = "graph"` (the executor returns each text's first hidden state) and `numerics = "xdna-bf16"` or `"xdna-bfp16"`. `executor = "xdna-cpu-reference"` with `numerics = "cpu-f32"` runs the same encoder without the NPU.

`cargo run --release -p hanzo-engine --features xdna-npu --example xdna_check -- MODEL_DIR REFERENCE.jsonl OUT.json` compares every kernel and the embeddings with the CPU and times them.

Future targets: Qualcomm Hexagon.

## Apple Neural Engine (`hanzo-npu`)

`hanzo-npu` writes a Qwen3.5-family or Gemma 4 text model as a Core ML program and runs it on the Apple Neural Engine. It is a crate of its own, not a `GraphExecutor`, and the server does not load it yet.

`cargo run --release -p hanzo-npu --example gemma -- MODEL_DIR CACHE_DIR CASES.json neural 32` runs `google/gemma-4-E2B-it-qat-mobile-transformers`. There is one form of it: the checkpoint's integers held as float16, with activations, keys and values rounded to the checkpoint's own scales. Without that rounding it is right on 9 of 40 cases. Keeping the weights as 2 and 4 bit palettes gave the same answers and a slower choice (144 ms median, p95 167 ms).

A desktop-control choice among 8 candidates, 40 cases, M4 Max 128 GB, shared machine, provisional:

| runtime | right of 40 | same pick as LiteRT CPU | same pick as LiteRT Neural Engine | median ms | p95 ms |
|---|---|---|---|---|---|
| `hanzo-npu`, Neural Engine | 29 | 35 | 33 | 103 | 112 |
| LiteRT-LM 0.21.0, Neural Engine | 31 | 36 | 40 | 49 | 57 |
| LiteRT-LM 0.21.0, CPU | 30 | 40 | 36 | 313 | 547 |

A sliding-window layer keeps and attends to only the 511 positions before a chunk; a full-attention layer keeps the whole context. The rows above were measured with every layer keeping the whole context.

The outputs are not yet identical: LiteRT's two builds agree with each other on 36 picks of 40. LiteRT runs Google's own packed builds of the model (`litert-community`), and `hanzo-bench/step` drives it.

## Numerics Fingerprint Rule

Vectors from different numerics classes must never be mixed. The manifest `numerics` field records the class (for example `cix-zhouyi-v3-w8a8`); The server does not serve NPU models yet; when it does, it must report this class and refuse to mix classes in one response. CIX w8a8 is about 0.992 cosine against FP32; FP32/FP16 paths are 0.9999+.

## CIX limits

- With an NPU driver that does not flush output buffers when a job completes, the host can read cache lines from before the NPU wrote, so parts of a vector hold the previous job's values and no error is reported. The executor therefore runs one inference per graph at load to find its output buffer and drops the cached lines of that buffer before every read. If the buffer cannot be identified, load logs a warning and every read sweeps all NPU mappings, which is slow. `ENGINE_NPU_CIX_OUTPUT_SYNC=0` (legacy `HANZO_NPU_CIX_OUTPUT_SYNC`) turns this off, for measurement only.

## Hardware Tests

CIX: `cargo test -p hanzo-engine --features cix-npu -- --ignored cix_hardware` on a Sky1 board with the NPU driver. Build the reference bucket graphs, set `HANZO_NPU_CIX_LIB` to the vendor `libnoe.so`, place `.cix` graph files in the model directory, and run `build_model_from_dir()`.
