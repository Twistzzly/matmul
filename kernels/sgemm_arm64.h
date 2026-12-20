#ifndef SGEMM_ARM64_H
#define SGEMM_ARM64_H

#include <stdio.h>

/*
 * ARM64 kernels added in this fork.
 *
 * Upstream matmul.c uses algorithm IDs 0..7. The IDs below are handled by
 * kernels/sgemm_dispatch.c and share the upstream output convention: the
 * result is a float** built like upstream's mat_init(), whose rows alias one
 * contiguous row-major block. Inputs a and b are the contiguous row-major
 * n x n buffers behind upstream's float** matrices (a[0], b[0]).
 */
#define MAT_MUL_ARM64_FIRST 8
#define MAT_MUL_ALGO_V1_IKJ 8
#define MAT_MUL_ALGO_V2_BLOCKED 9
#define MAT_MUL_ALGO_V3_NEON 10
#define MAT_MUL_ALGO_V4_TUNED 11
#define MAT_MUL_ALGO_V5_MT 12
#define MAT_MUL_ALGO_V6_INT8 13
#define MAT_MUL_ALGO_V7_INT8_MT 14
#define MAT_MUL_ARM64_LAST MAT_MUL_ALGO_V7_INT8_MT

float **mat_mul_arm64(int algo, int n, const float *a, const float *b, int nthreads);
int mat_mul_arm64_valid(int algo);
int mat_mul_arm64_is_quantized(int algo);
int mat_mul_arm64_threads(int algo, int n, int nthreads);
int mat_mul_arm64_default_threads(void);
void mat_mul_arm64_usage(FILE *fp);

#endif
