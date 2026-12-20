#ifndef SGEMM_V4_TUNED_H
#define SGEMM_V4_TUNED_H

/*
 * Compute C[m0:m1, :] += A[m0:m1, :] * B for row-major matrices with
 * 0 <= m0 <= m1 <= M. C must be zero-initialised. Returns 0 on success.
 * Exported so that V5 can reuse the tuned single-thread kernel per thread.
 */
int sgemm_v4_rows(int m0, int m1, int N, int K,
		  const float *restrict A, const float *restrict B, float *restrict C);

#endif
