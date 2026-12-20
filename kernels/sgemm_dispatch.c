/*
 * Dispatcher for the ARM64 kernels added in this fork.
 */
#include <stdlib.h>
#include "sgemm_arm64.h"

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

float **mat_mul_v1_ikj(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b);
float **mat_mul_v2_blocked(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b);
float **mat_mul_v3_neon(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b);
float **mat_mul_v4_tuned(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b);
float **mat_mul_v5_mt(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b, int nthreads);
int mat_mul_v5_effective_threads(int n, int nthreads);
float **mat_mul_v6_int8(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b);
float **mat_mul_v7_int8_mt(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b, int nthreads);
int mat_mul_v7_effective_threads(int n, int nthreads);

/* Default worker count: number of performance cores on Apple Silicon. */
int mat_mul_arm64_default_threads(void)
{
#ifdef __APPLE__
	int n = 0;
	size_t len = sizeof(n);
	if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, NULL, 0) == 0 && n > 0)
		return n;
	len = sizeof(n);
	if (sysctlbyname("hw.ncpu", &n, &len, NULL, 0) == 0 && n > 0)
		return n;
#endif
	return 1;
}

int mat_mul_arm64_valid(int algo)
{
	return algo >= MAT_MUL_ARM64_FIRST && algo <= MAT_MUL_ARM64_LAST;
}

int mat_mul_arm64_is_quantized(int algo)
{
	return algo >= MAT_MUL_ALGO_V6_INT8 && algo <= MAT_MUL_ARM64_LAST;
}

int mat_mul_arm64_threads(int algo, int n, int nthreads)
{
	if (algo == MAT_MUL_ALGO_V5_MT)
		return mat_mul_v5_effective_threads(n, nthreads);
	if (algo == MAT_MUL_ALGO_V7_INT8_MT)
		return mat_mul_v7_effective_threads(n, nthreads);
	return 1;
}

float **mat_mul_arm64(int algo, int n, const float *a, const float *b, int nthreads)
{
	switch (algo) {
	case MAT_MUL_ALGO_V1_IKJ:
		return mat_mul_v1_ikj(n, n, a, n, b);
	case MAT_MUL_ALGO_V2_BLOCKED:
		return mat_mul_v2_blocked(n, n, a, n, b);
	case MAT_MUL_ALGO_V3_NEON:
		return mat_mul_v3_neon(n, n, a, n, b);
	case MAT_MUL_ALGO_V4_TUNED:
		return mat_mul_v4_tuned(n, n, a, n, b);
	case MAT_MUL_ALGO_V5_MT:
		return mat_mul_v5_mt(n, n, a, n, b, nthreads);
	case MAT_MUL_ALGO_V6_INT8:
		return mat_mul_v6_int8(n, n, a, n, b);
	case MAT_MUL_ALGO_V7_INT8_MT:
		return mat_mul_v7_int8_mt(n, n, a, n, b, nthreads);
	default:
		return NULL;
	}
}

void mat_mul_arm64_usage(FILE *fp)
{
	fprintf(fp, "            8: V1 loop interchange i-k-j (single thread)\n");
	fprintf(fp, "            9: V2 V1 + cache blocking MC/KC/NC (single thread)\n");
	fprintf(fp, "           10: V3 V2 + packing + NEON 8x8 register-blocked micro-kernel\n");
	fprintf(fp, "           11: V4 tuned NEON 8x12 micro-kernel, k-unroll x4, prefetch (1 thread)\n");
	fprintf(fp, "           12: V5 V4 multi-threaded on P-cores (pthreads, -t threads, 0 = auto)\n");
	fprintf(fp, "           13: V6 INT8 quantised GEMM with NEON SDOT (1 thread, incl. quantise/dequantise)\n");
	fprintf(fp, "           14: V7 V6 multi-threaded INT8 SDOT (-t threads, 0 = auto)\n");
}
