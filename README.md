# matmul (fork) — ARM64 SGEMM optimisation ladder and INT8 quantisation

This repository is a fork of [attractivechaos/matmul](https://github.com/attractivechaos/matmul)
created for the course project **《计算机组成与体系结构》 #自选-01 ARM64（Apple Silicon M5）SGEMM 多级性能优化与 INT8 量化**.

The upstream benchmark (algorithms 0–7, built with `-O2`) is kept unchanged as the
baseline; all additions live in `kernels/`, `tests/`, `tools/`, `scripts/` and the
fork-specific hooks in `matmul.c` / `Makefile` (additions are MIT licensed, see `LICENSE`).

- Materials repository (docs, raw logs, data tables, figures, report): <https://github.com/Twistzzly/matmul-materials>
- Target machine: Apple M5 (Mac17,2, 10 cores = 4 P + 6 E, macOS 27.2, Apple clang 21.0.0), `clang -O3 -mcpu=native`

## What was added

| Version | `-a` | tag | Kernel (`kernels/`) | Idea |
|---|---|---|---|---|
| V0 | 0 | upstream `d225edf` | `matmul.c` (upstream) | naive i-j-k, `-O2` baseline |
| V1 | 8 | `v1-ikj` | `sgemm_v1_ikj.c` | i-k-j loop interchange (compiler auto-vectorises to `fmla.4s`) |
| V2 | 9 | `v2-blocked` | `sgemm_v2_blocked.c` | V1 + cache blocking MC=128, KC=12, NC=1024 (B block resident in L1) |
| V3 | 10 | `v3-neon` | `sgemm_v3_neon.c` | GotoBLAS-style pack A/B + NEON 8x8 micro-kernel (16 `float32x4` accumulators), MC=128 KC=256 NC=512 |
| V4 | 11 | `v4-tuned` | `sgemm_v4_tuned.c` | 8x12 micro-kernel (24 accumulators), k-unroll x4, prefetch switch, NC=768; exports `sgemm_v4_rows()` |
| V5 | 12 | `v5-mt` | `sgemm_v5_mt.c` | pthreads: row-range split aligned to 8-row panels, `QOS_CLASS_USER_INTERACTIVE` to stay on P-cores, `-t` threads |
| V6 | 13 | `v6-int8` | `sgemm_v6_int8.c` | symmetric per-tensor INT8 quantisation (round-to-nearest, `vcvtnq_s32_f32`) + NEON `sdotq_s32` 8x8 micro-kernel; timed end-to-end (quantise + pack + compute + dequantise) |
| V7 | 14 | `v7-int8-mt` | `sgemm_v7_int8_mt.c` | multi-threaded INT8: mutex/condvar barrier over 3 phases (amax / quantise+pack / compute) |

Harness extensions in `matmul.c`: `-r` repetitions (median/mean/std), `-w` warm-up, `-t` threads,
`-c` check against the naive code, machine-readable `RESULT ...` line, wall time via `CLOCK_MONOTONIC_RAW`.
FP32 kernels are checked to `rel_fro <= 1e-5` (measured <= 4.1e-7), INT8 kernels to `1e-2`.

## Build and run

```sh
scripts/build_all.sh           # bin/matmul, bin/matmul_accel (CBLAS=accelerate), bin/matmul_o3 (flags-only control), tests/test_correctness, tools/calibrate
make test                      # 22 sizes x 2 thread settings x 7 kernels = 308 checks
./bin/matmul -n 2048 -a 11 -r 5 -w 1          # V4, single thread
./bin/matmul -n 2048 -a 12 -t 4 -r 5 -w 1     # V5, 4 threads (0 = auto = P-core count)
./bin/matmul -n 2048 -a 14 -t 4 -r 5 -w 1     # V7 INT8, 4 threads
./bin/matmul -n 512 -a 11 -r 1 -w 0 -c        # check against naive (V1-V7)
python3 scripts/bench.py --suite all --logdir ../matmul-materials/logs/<run_id>   # full suite
scripts/sweep_params.sh ../matmul-materials/logs/<run_id>/param_sweep.txt         # V2/V3/V4 parameter sweeps
```

Selected results (run `20261219_run1`, N=2048, medians of 5 runs; see the materials repo for full logs and report):

| Version | threads | wall (s) | throughput | speedup vs V0 |
|---|---:|---:|---:|---:|
| V0 naive (`-a 0`, `-O2`) | 1 | 10.951 | 1.57 GFLOP/s | 1.0x |
| V1 | 1 | 0.4835 | 35.5 GFLOP/s | 22.6x |
| V2 | 1 | 0.3963 | 43.4 GFLOP/s | 27.6x |
| V3 | 1 | 0.1492 | 115.2 GFLOP/s | 73.4x |
| V4 | 1 | 0.1343 | 127.9 GFLOP/s | 81.6x |
| V5 | 4 | 0.03556 | 483.1 GFLOP/s | 308.0x |
| V6 INT8 (equivalent GOP/s) | 1 | 0.05158 | 333.1 GOP/s | 212.3x |
| V7 INT8 (equivalent GOP/s) | 4 | 0.01428 | 1202.8 GOP/s | 766.7x |
| V5 | 10 | 0.02586 | 664.4 GFLOP/s | 423.5x |
| V7 INT8 | 10 | 0.01001 | 1715.9 GOP/s | 1093.8x |

Note: upstream algorithms 0–7 are unchanged; INT8 throughput is reported as `2*N^3 / wall` for
comparison on the same scale and is labelled as equivalent GOP/s.

---

## Upstream README (attractivechaos/matmul)

This repo evaluates different matrix multiplication implementations given two
large square matrices (2000-by-2000 in the following example):

|Implementation |Long description|
|:--------------|:---------------|
|Naive          |Most obvious implementation|
|Transposed     |Transposing the second matrix for cache efficiency|
|sdot w/o hints |Replacing the inner loop with [BLAS sdot()][sdot]|
|sdot with hints|sdot() with a bit unrolled loop|
|SSE sdot       |vectorized sdot() with explicit SSE instructions|
|SSE+tiling sdot|SSE sdot() with [loop tiling][looptile]|
|OpenBLAS sdot  |sdot() provided by OpenBLAS|
|OpenBLAS sgemm |sgemm() provided by OpenBLAS|

To compile the evaluation program:
```sh
make CBLAS=/path/to/cblas/prefix
```
or omit the `CBLAS` setting you don't have it. After compilation, use
```sh
./matmul -h
```
to see the available options. Here is the result on my machines:

|Implementation |-a |Linux,-n2000|Linux,-n4000|Linux/icc,-n4000|Mac,-n2000|
|:--------------|:-:|-----------:|-----------:|---------------:|---------:|
|Naive          | 0 |7.53 sec    | 188.85 sec |173.76 sec|77.45 sec |
|Transposed     | 1 |6.66 sec    |  55.48 sec |21.04 sec | 9.73 sec |
|sdot w/o hints | 4 |6.66 sec    |  55.04 sec |21.35 sec | 9.70 sec |
|sdot with hints| 3 |2.41 sec    |  29.47 sec |21.69 sec | 2.92 sec |
|SSE sdot       | 2 |1.36 sec    |  21.79 sec |22.18 sec | 2.92 sec |
|SSE+tiling sdot| 7 |1.11 sec    |  10.84 sec |10.97 sec | 1.90 sec |
|OpenBLAS sdot  | 5 |2.69 sec    |  28.87 sec |          | 5.61 sec |
|OpenBLAS sgemm | 6 |0.63 sec    |   4.91 sec |          | 0.86 sec |
|[uBLAS][ublas] |   |7.43 sec    | 165.74 sec |          |          |
|[Eigen][eigen] |   |0.61 sec    |   4.76 sec | 5.01 sec | 0.85 sec |

The machine configurations are as follows:

|Machine|CPU                        |OS         |Compiler  |
|:------|:--------------------------|:----------|:---------|
|Linux  |[2.6 GHz Xeon E5-2697][linuxcpu]       |CentOS 6   |gcc-4.4.7/icc-15.0.3 |
|Mac    |[1.7 GHz Intel Core i5-2557M][maccpu]  |OS X 10.9.5|clang-600.0.57/LLVM-3.5svn|

On both machines, [OpenBLAS][oblas]-0.2.18 is compiled with the following
options (no AVX or multithreading):
```sh
TARGET=CORE2
BINARY=64
USE_THREAD=0
NO_SHARED=1
ONLY_CBLAS=1
NO_LAPACK=1
NO_LAPACKE=1
```

[oblas]: http://www.openblas.net/
[sdot]: http://www.netlib.org/lapack/lug/node145.html
[maccpu]: http://ark.intel.com/products/54620
[linuxcpu]: http://ark.intel.com/products/81059
[looptile]: https://en.wikipedia.org/wiki/Loop_tiling
[ublas]: http://www.boost.org/doc/libs/1_61_0/libs/numeric/ublas/doc/
[eigen]: http://eigen.tuxfamily.org/index.php?title=Main_Page
