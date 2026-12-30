# AMD XDNA hardware check

Runs BGE-M3 with the weight multiplications on the NPU, compares every kernel
and the embeddings with the CPU, and times both. It has passed on XDNA1. The
XDNA2 kernels compile but have never run on XDNA2 hardware.

## Setup

Ubuntu 24.04 with kernel 6.17 or newer, or any kernel with a working `amdxdna`
driver (then leave out `amdxdna-dkms`):

    sudo add-apt-repository ppa:amd-team/xrt
    sudo apt update
    sudo apt install g++ uuid-dev libxrt2 libxrt-npu2 libxrt-dev libxrt-utils libxrt-utils-npu amdxdna-dkms
    sudo usermod -aG render "$USER"

Reboot, then check that `xrt-smi examine` lists the NPU.

## Kernels

They need no NPU to build. With mlir-aie v1.5.0:

    git clone --depth 1 --branch v1.5.0 https://github.com/Xilinx/mlir-aie
    python3 -m venv venv && . venv/bin/activate
    pip install mlir_aie==1.5.0 -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/v1.5.0
    pip install -r mlir-aie/utils/peano-requirements.txt
    python3 scripts/xdna/build_kernels.py mlir-aie check/kernels/npu2-bf16 --dev npu2
    python3 scripts/xdna/build_kernels.py mlir-aie check/kernels/npu2-bfp16 --dev npu2 --bfp16

For XDNA1, build `check/kernels/npu-bf16` with `--dev npu`.

## Run

    cargo build --release -p hanzo-engine --features xdna-npu --example xdna_check
    mkdir -p check/bin check/src
    cp target/release/examples/xdna_check check/bin/
    cp scripts/xdna/xrt_shim.cpp check/src/
    cp scripts/xdna/run.sh check/

`check/reference.jsonl` holds 32 lines, each `{"text": ..., "vector": [...]}`,
with normalized f32 vectors from another implementation such as
sentence-transformers.

The model directory needs `config.json`, `tokenizer.json` and
`pytorch_model.bin` from `BAAI/bge-m3`. The weights stay locked in memory, about
600 MB, so raise the limit for this terminal first:

    sudo prlimit --pid $$ --memlock=unlimited:unlimited
    check/run.sh MODEL_DIR

Results are in `check/results/`.
