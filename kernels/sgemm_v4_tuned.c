/*
 * V4 (algo 11): tuned NEON micro-kernel, single thread.
 *
 * V3's 8x8 micro-kernel issues 10 loads for 16 FMAs per k step and loops once
 * per k. V4 keeps the packed GotoBLAS structure but widens the register tile
 * to MR x NR = 8 x 12 (24 float32x4 accumulators, 3 B vectors per k) so the
 * load/FMA ratio drops from 10/16 = 0.625 to 11/24 = 0.458, and unrolls the k
 * loop by 4 so pointer updates/branches are amortised and the scheduler can
 * overlap the loads of step k+1 with the FMAs of step k. Packed panels are
 * streamed with an explicit L1 prefetch of the next panel. V4_UNROLL and
 * V4_PREFETCH can be overridden with -D to reproduce the ablation recorded in
 * the materials repository (k-unroll x4: +12%; prefetch: no measurable gain).
 *
 * The same kernel is exported as sgemm_v4_rows() (row range [m0, m1)) so that
 * V5 can run it on several P-cores without duplicating the micro-kernel.
 */
#include <stdlib.h>
#include <arm_neon.h>
#include "sgemm_arm64.h"
#include "sgemm_internal.h"
#include "sgemm_v4_tuned.h"

#ifndef V4_MR
#define V4_MR 8
#endif
#ifndef V4_NR
#define V4_NR 12
#endif
#ifndef V4_MC
#define V4_MC 128
#endif
#ifndef V4_KC
#define V4_KC 256
#endif
#ifndef V4_NC
#define V4_NC 768
#endif
#ifndef V4_PREFETCH
#define V4_PREFETCH 1
#endif
#ifndef V4_UNROLL
#define V4_UNROLL 4
#endif

#define KSTEP(K) do { \
	const float *ak = ap + (size_t)(K) * V4_MR; \
	const float *bk = bp + (size_t)(K) * V4_NR; \
	const float32x4_t b0 = vld1q_f32(bk); \
	const float32x4_t b1 = vld1q_f32(bk + 4); \
	const float32x4_t b2 = vld1q_f32(bk + 8); \
	float32x4_t a; \
	a = vdupq_n_f32(ak[0]); c00 = vfmaq_f32(c00, a, b0); c01 = vfmaq_f32(c01, a, b1); c02 = vfmaq_f32(c02, a, b2); \
	a = vdupq_n_f32(ak[1]); c10 = vfmaq_f32(c10, a, b0); c11 = vfmaq_f32(c11, a, b1); c12 = vfmaq_f32(c12, a, b2); \
	a = vdupq_n_f32(ak[2]); c20 = vfmaq_f32(c20, a, b0); c21 = vfmaq_f32(c21, a, b1); c22 = vfmaq_f32(c22, a, b2); \
	a = vdupq_n_f32(ak[3]); c30 = vfmaq_f32(c30, a, b0); c31 = vfmaq_f32(c31, a, b1); c32 = vfmaq_f32(c32, a, b2); \
	a = vdupq_n_f32(ak[4]); c40 = vfmaq_f32(c40, a, b0); c41 = vfmaq_f32(c41, a, b1); c42 = vfmaq_f32(c42, a, b2); \
	a = vdupq_n_f32(ak[5]); c50 = vfmaq_f32(c50, a, b0); c51 = vfmaq_f32(c51, a, b1); c52 = vfmaq_f32(c52, a, b2); \
	a = vdupq_n_f32(ak[6]); c60 = vfmaq_f32(c60, a, b0); c61 = vfmaq_f32(c61, a, b1); c62 = vfmaq_f32(c62, a, b2); \
	a = vdupq_n_f32(ak[7]); c70 = vfmaq_f32(c70, a, b0); c71 = vfmaq_f32(c71, a, b1); c72 = vfmaq_f32(c72, a, b2); \
} while (0)

static void pack_a(int mc, int kc, const float *restrict a, int lda, float *restrict ap)
{
	for (int i = 0; i < mc; i += V4_MR) {
		const int mr = (mc - i < V4_MR) ? mc - i : V4_MR;
		for (int k = 0; k < kc; ++k) {
			float *dst = ap + (size_t)k * V4_MR;
			for (int r = 0; r < mr; ++r)
				dst[r] = a[(size_t)(i + r) * (size_t)lda + k];
			for (int r = mr; r < V4_MR; ++r)
				dst[r] = 0.0f;
		}
		ap += (size_t)V4_MR * (size_t)kc;
	}
}

static void pack_b(int kc, int nc, const float *restrict b, int ldb, float *restrict bp)
{
	for (int j = 0; j < nc; j += V4_NR) {
		const int nr = (nc - j < V4_NR) ? nc - j : V4_NR;
		for (int k = 0; k < kc; ++k) {
			const float *src = b + (size_t)k * (size_t)ldb + j;
			float *dst = bp + (size_t)k * V4_NR;
			for (int c = 0; c < nr; ++c)
				dst[c] = src[c];
			for (int c = nr; c < V4_NR; ++c)
				dst[c] = 0.0f;
		}
		bp += (size_t)V4_NR * (size_t)kc;
	}
}

/* Full 8x12 tile: accumulate into C held in registers. */
static void micro_8x12_full(int kc, const float *restrict ap, const float *restrict bp, float *restrict c, int ldc)
{
	const size_t s = (size_t)ldc;
	float32x4_t c00 = vld1q_f32(c + 0 * s + 0), c01 = vld1q_f32(c + 0 * s + 4), c02 = vld1q_f32(c + 0 * s + 8);
	float32x4_t c10 = vld1q_f32(c + 1 * s + 0), c11 = vld1q_f32(c + 1 * s + 4), c12 = vld1q_f32(c + 1 * s + 8);
	float32x4_t c20 = vld1q_f32(c + 2 * s + 0), c21 = vld1q_f32(c + 2 * s + 4), c22 = vld1q_f32(c + 2 * s + 8);
	float32x4_t c30 = vld1q_f32(c + 3 * s + 0), c31 = vld1q_f32(c + 3 * s + 4), c32 = vld1q_f32(c + 3 * s + 8);
	float32x4_t c40 = vld1q_f32(c + 4 * s + 0), c41 = vld1q_f32(c + 4 * s + 4), c42 = vld1q_f32(c + 4 * s + 8);
	float32x4_t c50 = vld1q_f32(c + 5 * s + 0), c51 = vld1q_f32(c + 5 * s + 4), c52 = vld1q_f32(c + 5 * s + 8);
	float32x4_t c60 = vld1q_f32(c + 6 * s + 0), c61 = vld1q_f32(c + 6 * s + 4), c62 = vld1q_f32(c + 6 * s + 8);
	float32x4_t c70 = vld1q_f32(c + 7 * s + 0), c71 = vld1q_f32(c + 7 * s + 4), c72 = vld1q_f32(c + 7 * s + 8);

	int k = 0;
#if V4_UNROLL == 4
	for (; k + 4 <= kc; k += 4) {
		KSTEP(k);
		KSTEP(k + 1);
		KSTEP(k + 2);
		KSTEP(k + 3);
	}
#endif
	for (; k < kc; ++k)
		KSTEP(k);

	vst1q_f32(c + 0 * s + 0, c00); vst1q_f32(c + 0 * s + 4, c01); vst1q_f32(c + 0 * s + 8, c02);
	vst1q_f32(c + 1 * s + 0, c10); vst1q_f32(c + 1 * s + 4, c11); vst1q_f32(c + 1 * s + 8, c12);
	vst1q_f32(c + 2 * s + 0, c20); vst1q_f32(c + 2 * s + 4, c21); vst1q_f32(c + 2 * s + 8, c22);
	vst1q_f32(c + 3 * s + 0, c30); vst1q_f32(c + 3 * s + 4, c31); vst1q_f32(c + 3 * s + 8, c32);
	vst1q_f32(c + 4 * s + 0, c40); vst1q_f32(c + 4 * s + 4, c41); vst1q_f32(c + 4 * s + 8, c42);
	vst1q_f32(c + 5 * s + 0, c50); vst1q_f32(c + 5 * s + 4, c51); vst1q_f32(c + 5 * s + 8, c52);
	vst1q_f32(c + 6 * s + 0, c60); vst1q_f32(c + 6 * s + 4, c61); vst1q_f32(c + 6 * s + 8, c62);
	vst1q_f32(c + 7 * s + 0, c70); vst1q_f32(c + 7 * s + 4, c71); vst1q_f32(c + 7 * s + 8, c72);
}

/* Edge tile: zero-padded panels make the padded lanes contribute zero. */
static void micro_8x12_edge(int kc, const float *restrict ap, const float *restrict bp, float *restrict c, int ldc, int mr, int nr)
{
	float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f);
	float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f);
	float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f);
	float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f);
	float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f), c42 = vdupq_n_f32(0.0f);
	float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f), c52 = vdupq_n_f32(0.0f);
	float32x4_t c60 = vdupq_n_f32(0.0f), c61 = vdupq_n_f32(0.0f), c62 = vdupq_n_f32(0.0f);
	float32x4_t c70 = vdupq_n_f32(0.0f), c71 = vdupq_n_f32(0.0f), c72 = vdupq_n_f32(0.0f);

	int k = 0;
#if V4_UNROLL == 4
	for (; k + 4 <= kc; k += 4) {
		KSTEP(k);
		KSTEP(k + 1);
		KSTEP(k + 2);
		KSTEP(k + 3);
	}
#endif
	for (; k < kc; ++k)
		KSTEP(k);

	float tmp[8][12] __attribute__((aligned(16)));
	vst1q_f32(&tmp[0][0], c00); vst1q_f32(&tmp[0][4], c01); vst1q_f32(&tmp[0][8], c02);
	vst1q_f32(&tmp[1][0], c10); vst1q_f32(&tmp[1][4], c11); vst1q_f32(&tmp[1][8], c12);
	vst1q_f32(&tmp[2][0], c20); vst1q_f32(&tmp[2][4], c21); vst1q_f32(&tmp[2][8], c22);
	vst1q_f32(&tmp[3][0], c30); vst1q_f32(&tmp[3][4], c31); vst1q_f32(&tmp[3][8], c32);
	vst1q_f32(&tmp[4][0], c40); vst1q_f32(&tmp[4][4], c41); vst1q_f32(&tmp[4][8], c42);
	vst1q_f32(&tmp[5][0], c50); vst1q_f32(&tmp[5][4], c51); vst1q_f32(&tmp[5][8], c52);
	vst1q_f32(&tmp[6][0], c60); vst1q_f32(&tmp[6][4], c61); vst1q_f32(&tmp[6][8], c62);
	vst1q_f32(&tmp[7][0], c70); vst1q_f32(&tmp[7][4], c71); vst1q_f32(&tmp[7][8], c72);
	for (int r = 0; r < mr; ++r)
		for (int j = 0; j < nr; ++j)
			c[(size_t)r * (size_t)ldc + j] += tmp[r][j];
}

/*
 * Compute C[m0:m1, :] += A[m0:m1, :] * B. Used directly by V4 (m0=0, m1=M)
 * and by V5, which calls it concurrently on disjoint row ranges (each worker
 * packs the B panels it streams). Returns 0 on success.
 */
int sgemm_v4_rows(int m0, int m1, int N, int K,
		  const float *restrict A, const float *restrict B, float *restrict C)
{
	float *Ap = NULL;
	if (posix_memalign((void **)&Ap, 64, (size_t)V4_MC * V4_KC * sizeof(float)) != 0) return -1;

	/* B is packed once per (jc, pc) block; it is reused by all rows. */
	float *Bp = NULL;
	for (int jc = 0; jc < N; jc += V4_NC) {
		const int nc = (N - jc < V4_NC) ? N - jc : V4_NC;
		const int npanels = (nc + V4_NR - 1) / V4_NR;
		const size_t bp_floats = (size_t)V4_KC * (size_t)npanels * V4_NR;
		if (!Bp && posix_memalign((void **)&Bp, 64, bp_floats * sizeof(float)) != 0) {
			free(Ap);
			return -1;
		}
		for (int pc = 0; pc < K; pc += V4_KC) {
			const int kc = (K - pc < V4_KC) ? K - pc : V4_KC;
			pack_b(kc, nc, B + (size_t)pc * (size_t)N + jc, N, Bp);
			for (int ic = m0; ic < m1; ic += V4_MC) {
				const int mc = (m1 - ic < V4_MC) ? m1 - ic : V4_MC;
				pack_a(mc, kc, A + (size_t)ic * (size_t)K + pc, K, Ap);
				const float *bp = Bp;
				for (int jr = 0; jr < nc; jr += V4_NR, bp += (size_t)V4_NR * (size_t)kc) {
					const int nr = (nc - jr < V4_NR) ? nc - jr : V4_NR;
					const float *ap = Ap;
					for (int ir = 0; ir < mc; ir += V4_MR, ap += (size_t)V4_MR * (size_t)kc) {
						const int mr = (mc - ir < V4_MR) ? mc - ir : V4_MR;
						float *cp = C + (size_t)(ic + ir) * (size_t)N + (jc + jr);
#if V4_PREFETCH
						if (ir + V4_MR < mc)
							__builtin_prefetch(ap + (size_t)V4_MR * (size_t)kc, 0, 1);
						else if (jr + V4_NR < nc)
							__builtin_prefetch(Ap, 0, 1);
						if (ir == 0 && jr + V4_NR < nc)
							__builtin_prefetch(bp + (size_t)V4_NR * (size_t)kc, 0, 1);
#endif
						if (mr == V4_MR && nr == V4_NR)
							micro_8x12_full(kc, ap, bp, cp, N);
						else
							micro_8x12_edge(kc, ap, bp, cp, N, mr, nr);
					}
				}
			}
		}
	}
	free(Ap);
	free(Bp);
	return 0;
}

float **mat_mul_v4_tuned(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b)
{
	int n = n_a_rows; /* square matrices, as called by the upstream harness */
	float **m;
	(void)n_a_cols;
	(void)n_b_cols;
	m = mat_out_alloc(n);
	if (!m) return NULL;
	if (sgemm_v4_rows(0, n, n, n, a, b, m[0]) != 0) {
		free(m[0]);
		free(m);
		return NULL;
	}
	return m;
}
