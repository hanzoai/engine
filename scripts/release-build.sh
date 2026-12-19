#!/usr/bin/env bash
# Run inside the pinned source checkout. The workflow and source can be at
# different revisions when rebuilding an existing tag.
set -euo pipefail
platform="$1"
test "$(git rev-parse HEAD)" = "$SOURCE_SHA"
unset UPLOAD_TAG EXTRA_FEATURES HANZO_CUDA_ARCHS CUDA_COMPUTE_CAP CARGO_TARGET_DIR HANZO_ENGINE_VERSION
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
if [[ -n "$TAG" ]]; then
  export HANZO_ENGINE_VERSION="$TAG"
fi
name="hanzo-engine-$platform.tar.gz"
out="$PWD/../packages"
mkdir -p "$out"
native=true
case "$platform" in
  linux-arm64-cuda)
    test "$(uname -m)" = aarch64
    export CUDA_HOME=/usr/local/cuda-13.0
    export PATH="$CUDA_HOME/bin:$PATH"
    command -v cuobjdump
    # This script verifies the entire cubin list and compute_80 PTX.
    nice -n 10 bash scripts/build-cuda-release.sh --universal
    bin=target-cuda-universal/release/hanzo-engine
    ;;
  linux-amd64-rocm)
    test "$(uname -m)" = x86_64
    export ROCM_PATH=/opt/rocm PATH="/opt/rocm/bin:$PATH"
    export HANZO_ROCM_ARCHS=gfx90a,gfx942,gfx950,gfx1100,gfx1151,gfx1201
    CARGO_TARGET_DIR=target-rocm bash scripts/build-rocm-release.sh "$HANZO_ROCM_ARCHS"
    bin=target-rocm/release/hanzo-engine
    ;;
  linux-amd64-vulkan)
    test "$(uname -m)" = x86_64
    cargo build --release -p hanzo-cli --bin hanzo-engine --features vulkan
    bin=target/release/hanzo-engine
    ;;
  linux-amd64|linux-arm64)
    arch=x86_64
    [[ "$platform" != linux-arm64 ]] || arch=aarch64
    target="$arch-unknown-linux-gnu"
    rustup target add "$target"
    cargo zigbuild --release -p hanzo-cli --bin hanzo-engine --target "$target.2.17"
    bin="target/$target/release/hanzo-engine"
    [[ "$(uname -m)" = "$arch" ]] || native=false
    ;;
  darwin-amd64|darwin-arm64)
    arch=x86_64
    [[ "$platform" != darwin-arm64 ]] || arch=aarch64
    target="$arch-apple-darwin"
    rustup target add "$target"
    cargo build --release -p hanzo-cli --bin hanzo-engine --target "$target" --features metal,accelerate
    bin="target/$target/release/hanzo-engine"
    strip "$bin"
    [[ "$(uname -m)" = "$arch" || ( "$(uname -m)" = arm64 && "$arch" = aarch64 ) ]] || native=false
    ;;
  *) echo "Unknown platform $platform" >&2; exit 1 ;;
esac

test -x "$bin"
if [[ "$native" = true ]]; then
  actual="$("$bin" --version)"
  echo "$actual"
  read -r _ version _ <<< "$actual"
  [[ -z "$TAG" || "v$version" = "$TAG" ]] || { echo 'Wrong version' >&2; exit 1; }
else
  echo "Cross-compiled $platform. No runtime smoke on $(uname -m)."
fi
if [[ "$platform" = linux-arm64-cuda ]]; then
  if nvidia-smi >/dev/null 2>&1; then
    "$bin" doctor
    hub="${HF_HOME:-$HOME/.cache/huggingface}/hub"
    if [[ -z "${HANZO_SMOKE_MODEL:-}" ]]; then
      for d in "$hub"/models--*0.5B* "$hub"/models--*0.6B* "$hub"/models--*[Tt]iny*; do
        [[ -d "$d" ]] || continue
        HANZO_SMOKE_MODEL="$(basename "$d" | sed 's/^models--//; s/--/\//')"
        break
      done
    fi
    if [[ -n "${HANZO_SMOKE_MODEL:-}" ]]; then
      HF_HUB_OFFLINE=1 timeout 600 "$bin" run -m "$HANZO_SMOKE_MODEL" -i "Reply with one word." > smoke.txt
      test -s smoke.txt
    else
      echo 'No local smoke model selected. Skipping generation.'
    fi
  else
    echo 'No CUDA device. Compile and binary checks only.'
  fi
fi

# Package from the tested binary. Include both licenses and the repository NOTICE.
COPYFILE_DISABLE=1 tar -czf "$out/$name" LICENSE LICENSE-APACHE NOTICE -C "$(dirname "$bin")" hanzo-engine
cd "$out"
if command -v sha256sum >/dev/null; then
  sha256sum "$name" > "$name.sha256"
else
  shasum -a 256 "$name" > "$name.sha256"
fi
printf '%s\n' "$SOURCE_SHA" > "$name.commit"
