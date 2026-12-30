#!/bin/bash
# Reports the NPU setup, runs the correctness and speed checks, and packs the
# results. Usage: ./run.sh MODEL_DIR [ROUNDS]
set -u
kit=$(cd "$(dirname "$0")" && pwd)
model=${1:?usage: ./run.sh MODEL_DIR [ROUNDS]}
model=$(cd "$model" && pwd) || exit 1
rounds=${2:-5}
out=$kit/results
rm -rf "$out"
mkdir -p "$out"
log=$out/report.txt
exec > >(tee "$log") 2>&1

section() { printf '\n== %s\n' "$1"; }
pack() {
  sleep 1
  tar -C "$kit" -czf "$kit/xdna-results.tar.gz" results
  echo
  echo "Send back: $kit/xdna-results.tar.gz"
}
fail() { echo "STOP: $1"; pack; exit 1; }

section "system"
date -u +%FT%TZ
grep -m1 'model name' /proc/cpuinfo
echo "kernel: $(uname -r)"
( . /etc/os-release && echo "os: $PRETTY_NAME" )
free -g | sed -n 1,2p
echo "load: $(cat /proc/loadavg)"
echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"

section "NPU driver and firmware"
echo "amdxdna: $(cat /sys/module/amdxdna/version 2>/dev/null || modinfo -F vermagic amdxdna 2>/dev/null || echo missing)"
ls -l /dev/accel/ 2>&1
xrt-smi examine 2>&1 || true
echo "locked memory limit (KiB): $(ulimit -l)"
echo "groups: $(id -Gn)"

[ -e /dev/accel/accel0 ] || fail "no /dev/accel/accel0: the amdxdna driver did not bind the NPU"
[ -r /dev/accel/accel0 ] && [ -w /dev/accel/accel0 ] || fail "no access to /dev/accel/accel0: join the render group and log in again"
if [ "$(ulimit -l)" != unlimited ] && [ "$(ulimit -l)" -lt 1048576 ]; then
  fail "the locked-memory limit is too low; see the README"
fi
for f in config.json tokenizer.json; do [ -f "$model/$f" ] || fail "$model/$f is missing"; done
[ -f "$model/model.safetensors" ] || [ -f "$model/pytorch_model.bin" ] || fail "no weights in $model"

section "build the XRT bridge"
g++ -std=c++17 -O2 -fPIC -shared "$kit/src/xrt_shim.cpp" -o "$kit/libhanzo_xdna.so" -lxrt_coreutil ||
  fail "the bridge did not build: install g++, uuid-dev and libxrt-dev"
export ENGINE_NPU_XDNA_LIB=$kit/libhanzo_xdna.so

mkdir -p "$model/kernels" && cp -r "$kit"/kernels/* "$model/kernels/" ||
  fail "could not copy the kernels from $kit/kernels to $model/kernels"

section "checks"
"$kit/bin/xdna_check" "$model" "$kit/reference.jsonl" "$out/results.json" "$rounds"
status=$?
echo "exit status $status"

section "kernel messages from the NPU driver"
{ dmesg 2>/dev/null || journalctl -k -b --no-pager 2>/dev/null; } | grep -i -E 'amdxdna|accel' | tail -40 || true

pack
exit $status
