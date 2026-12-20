/*
 * V1 (algo 8): loop interchange i-k-j.
 *
 * Baseline V0 (upstream mat_mul0) is i-j-k: the inner k loop computes a single
 * dot product with a serial dependency on `t` and walks column j of B with
 * stride N floats (one cache line touched per element). V1 performs the same
 * O(N^3) work but exchanges the j and k loops:
 *
 *   for i: zero C[i][*]
 *     for k: a = A[i][k]
 *       for j: C[i][j] += a * B[k][j]
 *
 * B rows and C rows are now streamed contiguously, C's current row (N floats)
 * stays hot in L1, and the N independent updates of C[i][j] let the compiler
 * auto-vectorise the j loop with NEON FMLAs (this version uses no intrinsics).
 */
#include <stdlib.h>
#include "sgemm_arm64.h"
#include "sgemm_internal.h"

static void sgemm_v1_ikj(int n, const float *restrict a, const float *restrict b, float *restrict c)
{
	for (int i = 0; i < n; ++i) {
		const float *restrict ai = a + (size_t)i * (size_t)n;
		float *restrict ci = c + (size_t)i * (size_t)n;
		for (int j = 0; j < n; ++j)
			ci[j] = 0.0f;
		for (int k = 0; k < n; ++k) {
			const float aik = ai[k];
			const float *restrict bk = b + (size_t)k * (size_t)n;
			for (int j = 0; j < n; ++j)
				ci[j] += aik * bk[j];
		}
	}
}

float **mat_mul_v1_ikj(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b)
{
	int n = n_a_rows; /* square matrices, as called by the upstream harness */
	float **m;
	(void)n_a_cols;
	(void)n_b_cols;
	m = mat_out_alloc(n);
	if (!m) return NULL;
	sgemm_v1_ikj(n, a, b, m[0]);
	return m;
}
