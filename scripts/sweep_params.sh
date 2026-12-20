#!/usr/bin/env bash
# Block-size / tuning-parameter sweeps for V2, V3 and V4 at n=2048.
# Each configuration is rebuilt with -D overrides and measured with the same
# harness (warm-up 1, 3 timed runs). Output: one RESULT line per configuration.
# Usage: scripts/sweep_params.sh <out_log>
set -u
cd "$(dirname "$0")/.."
OUT="${1:-/tmp/param_sweep.txt}"
: > "$OUT"

run_cfg() {
  local algo=$1 label=$2; shift 2
  make clean >/dev/null 2>&1
  if ! make KERNEL_CFLAGS="-g -O3 -mcpu=native $*" >/dev/null 2>&1; then
    echo "### $label BUILD FAIL" >> "$OUT"
    return
  fi
  echo "### algo=$algo $label flags: $*" >> "$OUT"
  ./matmul -n 2048 -a "$algo" -r 3 -w 1 2>&1 | grep RESULT >> "$OUT"
}

# --- V2 (algo 9): MC KC NC ---
for cfg in "256 192 128" "256 96 128" "256 128 96" "128 192 64" "256 256 64" "128 96 128" \
           "64 96 128" "256 32 128" "256 64 128" "256 48 128" "128 32 256" "256 32 256" \
           "512 64 64" "256 128 64" "128 32 512" "128 16 512" "256 16 1024" "128 8 1024" \
           "128 32 1024" "256 8 2048" "128 16 2048" "64 8 1024" "256 8 1024" "128 4 1024" \
           "128 12 1024" "128 10 1024" "128 14 1024" "128 16 1024" "256 12 1024" \
           "128 12 768" "128 12 1536" "192 12 1024" "128 12 2048"; do
  set -- $cfg
  run_cfg 9 "V2 MC=$1 KC=$2 NC=$3" -DV2_MC=$1 -DV2_KC=$2 -DV2_NC=$3
done

# --- V3 (algo 10): MC KC NC ---
for cfg in "128 256 512" "64 256 512" "256 256 512" "128 128 512" "128 512 512" \
           "128 512 256" "96 256 512" "128 256 1024" "128 384 256" "64 512 256" \
           "256 512 1024" "128 1024 128" "64 128 1024" "192 256 256"; do
  set -- $cfg
  run_cfg 10 "V3 MC=$1 KC=$2 NC=$3" -DV3_MC=$1 -DV3_KC=$2 -DV3_NC=$3
done

# --- V4 (algo 11): prefetch / unroll ablation and block sizes ---
run_cfg 11 "V4 prefetch=0" -DV4_PREFETCH=0
run_cfg 11 "V4 prefetch=1" -DV4_PREFETCH=1
run_cfg 11 "V4 unroll=1 prefetch=0" -DV4_UNROLL=1 -DV4_PREFETCH=0
run_cfg 11 "V4 unroll=1 prefetch=1" -DV4_UNROLL=1 -DV4_PREFETCH=1
for cfg in "64 256 768" "192 256 768" "128 192 768" "128 320 768" "128 512 768" \
           "128 256 516" "128 256 192" "128 256 384" "128 512 384"; do
  set -- $cfg
  run_cfg 11 "V4 MC=$1 KC=$2 NC=$3" -DV4_MC=$1 -DV4_KC=$2 -DV4_NC=$3
done

# restore the default build
make clean >/dev/null 2>&1
make >/dev/null 2>&1
echo "sweep done: $(grep -c '^###' "$OUT") configurations" >> "$OUT"
