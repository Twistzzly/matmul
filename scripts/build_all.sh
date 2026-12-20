#!/bin/sh
# Build every binary used by the benchmark suite into ./bin (git-ignored):
#   bin/matmul        upstream harness (-O2) + ARM64 kernels (-O3 -mcpu=native)
#   bin/matmul_accel  same, with CBLAS -> system Accelerate (reference only)
#   bin/matmul_o3     same, but upstream matmul.c also built at -O3 -mcpu=native
#                     (flags-only control for the naive baseline)
set -e
cd "$(dirname "$0")/.."
CC=${CC:-clang}
make clean >/dev/null
mkdir -p bin

make >/dev/null && cp matmul bin/matmul

make clean >/dev/null
make CBLAS=accelerate >/dev/null && cp matmul bin/matmul_accel

make clean >/dev/null
make CFLAGS="-g -Wall -O2 -O3 -mcpu=native" >/dev/null && cp matmul bin/matmul_o3

make clean >/dev/null
make >/dev/null
make tests/test_correctness tools/calibrate >/dev/null

echo "built: $(ls bin | tr '\n' ' ')tests/test_correctness tools/calibrate"
