#!/bin/sh
# Smoke-test a CUDA build of hanzo-engine before it is published.
#
#   scripts/smoke-cuda.sh <binary> <compute-cap> [<expected-version>]
#
# <compute-cap> is the number the build targeted, e.g. 120 or 121.
#   1. The binary starts and prints its version (and it is the expected one).
#   2. cuobjdump finds machine code for sm_<cap> and PTX for the same target;
#      a build without them cannot run on that card, so it fails here.
#   3. Only where nvidia-smi works and the GPU has the same compute capability: `doctor`, and a
#      one-shot generation when a small model is already cached locally.
#      Nothing is downloaded; a missing model is a logged skip, not a failure.
set -eu

bin="${1:?usage: smoke-cuda.sh <binary> <compute-cap> [version]}"
cap="${2:?compute capability, e.g. 121}"
want="${3:-}"

out="$("$bin" --version)"
echo "version: $out"
got="$(printf '%s\n' "$out" | awk '{print $2}')"
if [ -n "$want" ] && [ "$got" != "${want#v}" ]; then
  echo "FAIL: binary reports $got, release is ${want#v}" >&2
  exit 1
fi

elf="$(cuobjdump --list-elf "$bin")"
ptx="$(cuobjdump --list-ptx "$bin")"
echo "--- cuobjdump --list-elf (architectures)"
printf '%s\n' "$elf" | grep -Eo 'sm_[0-9]+[a-z]?' | sort | uniq -c
echo "--- cuobjdump --list-ptx (architectures)"
printf '%s\n' "$ptx" | grep -Eo '(sm|compute)_[0-9]+[a-z]?' | sort | uniq -c
printf '%s\n' "$elf" | grep -Eq "sm_${cap}a?\b" \
  || { echo "FAIL: no sm_${cap} machine code in $bin" >&2; exit 1; }
printf '%s\n' "$ptx" | grep -Eq "(sm|compute)_${cap}a?\b" \
  || { echo "FAIL: no PTX for ${cap} in $bin" >&2; exit 1; }

if ! nvidia-smi >/dev/null 2>&1; then
  echo "skip GPU run: no working nvidia-smi on this runner (arch check above passed)"
  exit 0
fi
gpu="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. \r' || true)"
if [ "$gpu" != "$cap" ]; then
  echo "skip GPU run: runner GPU is sm_${gpu:-none}, this build targets sm_${cap}"
  exit 0
fi
"$bin" doctor

hub="${HF_HOME:-$HOME/.cache/huggingface}/hub"
model=""
if [ -n "${HANZO_SMOKE_MODEL:-}" ]; then
  d="$hub/models--$(printf '%s' "$HANZO_SMOKE_MODEL" | sed 's|/|--|g')"
  [ -d "$d" ] && model="$HANZO_SMOKE_MODEL"
else
  for d in "$hub"/models--*0.5B* "$hub"/models--*0.6B* "$hub"/models--*[Tt]iny*; do
    [ -d "$d" ] || continue
    model="$(basename "$d" | sed 's/^models--//; s/--/\//')"
    break
  done
fi
if [ -z "$model" ]; then
  echo "skip model load: no small model cached under $hub (set HANZO_SMOKE_MODEL to one that is)"
  exit 0
fi
echo "model load: $model"
HF_HUB_OFFLINE=1 timeout 600 "$bin" run -m "$model" -i "Reply with one word." | tee /tmp/smoke-out.txt
test -s /tmp/smoke-out.txt
