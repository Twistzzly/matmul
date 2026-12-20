/*
 * V2 (algo 9): cache blocking (loop tiling) on top of V1's i-k-j order.
 *
 * V1 streams all of B (N*N*4 bytes; 16 MiB at N=2048 = the whole P-cluster L2)
 * for every row of A, so at large N the working set falls out of L2. V2 keeps
 * V1's scalar/auto-vectorised inner loop but tiles the i, k and j loops:
 *
 *   for jc (NC) for pc (KC) for ic (MC)
 *     for i in block: for p in block: for j in block: C[i][j] += A[i][p] * B[p][j]
 *
 * Block sizes were picked by a parameter sweep on Apple M5 (P-core L1D
 * 128 KiB, L2 16 MiB). The winner (MC=128, KC=12, NC=1024) keeps the B block
 * at KC*NC*4 = 48 KiB, comfortably below the ~64 KiB L1 residency cliff seen
 * in the sweep, while NC=1024 keeps the inner vector loop long enough to
 * amortise loop overhead and MC=128 bounds the C block to 512 KiB in L2.
 * The macros can be overridden with -DV2_MC=... for repeated sweeps.
 */
#include <stdlib.h>
#include "sgemm_arm64.h"
#include "sgemm_internal.h"

#ifndef V2_MC
#define V2_MC 128
#endif
#ifndef V2_KC
#define V2_KC 12
#endif
#ifndef V2_NC
#define V2_NC 1024
#endif

static void sgemm_v2_blocked(int M, int N, int K,
			     const float *restrict A, const float *restrict B, float *restrict C)
{
	for (int jc = 0; jc < N; jc += V2_NC) {
		const int nc = (N - jc < V2_NC) ? N - jc : V2_NC;
		for (int pc = 0; pc < K; pc += V2_KC) {
			const int kc = (K - pc < V2_KC) ? K - pc : V2_KC;
			for (int ic = 0; ic < M; ic += V2_MC) {
				const int mc = (M - ic < V2_MC) ? M - ic : V2_MC;
				for (int i = 0; i < mc; ++i) {
					const float *restrict ai = A + (size_t)(ic + i) * (size_t)K + pc;
					float *restrict ci = C + (size_t)(ic + i) * (size_t)N + jc;
					if (pc == 0) {
						for (int j = 0; j < nc; ++j)
							ci[j] = 0.0f;
					}
					for (int p = 0; p < kc; ++p) {
						const float aip = ai[p];
						const float *restrict bk = B + (size_t)(pc + p) * (size_t)N + jc;
						for (int j = 0; j < nc; ++j)
							ci[j] += aip * bk[j];
					}
				}
			}
		}
	}
}

float **mat_mul_v2_blocked(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b)
{
	int n = n_a_rows; /* square matrices, as called by the upstream harness */
	float **m;
	(void)n_a_cols;
	(void)n_b_cols;
	m = mat_out_alloc(n);
	if (!m) return NULL;
	sgemm_v2_blocked(n, n, n, a, b, m[0]);
	return m;
}
