/*
 * V7 (algo 14): multi-threaded INT8 quantised GEMM (SDOT), on top of V6.
 *
 * Workers are spawned once and synchronise with a small mutex/condition
 * barrier (macOS does not provide pthread_barrier_t):
 *   phase 1  partial |max| over A and B row ranges -> barrier -> scales
 *   phase 2  quantise + pack A panels and B panels in parallel -> barrier
 *   phase 3  SDOT micro-kernels over disjoint A-panel ranges
 * The FP32-in/FP32-out timing therefore includes parallel quantisation and
 * dequantisation. Like V5, every worker requests QOS_CLASS_USER_INTERACTIVE
 * so that it is scheduled on a performance core.
 */
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "sgemm_arm64.h"
#include "sgemm_internal.h"
#include "sgemm_int8.h"

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#define V7_MAX_THREADS 64
#ifndef V7_IPB
#define V7_IPB 4
#endif
#ifndef V7_JCB
#define V7_JCB 64
#endif

typedef struct {
	int M, N, K, kg_total, mpan, npan, T;
	size_t panel_bytes;
	const float *A, *B;
	float *C;
	int8_t *Ap, *Bp;
	float partA[V7_MAX_THREADS], partB[V7_MAX_THREADS];
	float scale;
	pthread_mutex_t mtx;
	pthread_cond_t cv;
	int arrived, phase;
} v7_ctx;

static void v7_barrier(v7_ctx *c)
{
	int my;
	pthread_mutex_lock(&c->mtx);
	my = c->phase;
	if (++c->arrived == c->T) {
		c->arrived = 0;
		c->phase ^= 1;
		pthread_cond_broadcast(&c->cv);
	} else {
		while (c->phase == my)
			pthread_cond_wait(&c->cv, &c->mtx);
	}
	pthread_mutex_unlock(&c->mtx);
}

static void v7_compute_range(v7_ctx *c, int ip_begin, int ip_end)
{
	const int kg_total = c->kg_total;
	const size_t panel_bytes = c->panel_bytes;
	const int N = c->N;

	for (int jp0 = 0; jp0 < c->npan; jp0 += V7_JCB) {
		const int jp1 = (jp0 + V7_JCB < c->npan) ? jp0 + V7_JCB : c->npan;
		for (int ip0 = ip_begin; ip0 < ip_end; ip0 += V7_IPB) {
			const int ip1 = (ip0 + V7_IPB < ip_end) ? ip0 + V7_IPB : ip_end;
			for (int jp = jp0; jp < jp1; ++jp) {
				const int8_t *bp = c->Bp + (size_t)jp * panel_bytes;
				const int nr = (N - jp * I8_NR < I8_NR) ? N - jp * I8_NR : I8_NR;
				for (int ip = ip0; ip < ip1; ++ip) {
					const int8_t *ap = c->Ap + (size_t)ip * panel_bytes;
					const int mr = (c->M - ip * I8_MR < I8_MR) ? c->M - ip * I8_MR : I8_MR;
					float tile[8][8] __attribute__((aligned(16)));
					i8_micro_compute(kg_total, ap, bp, c->scale, tile);
					i8_store_tile(mr, nr, tile, c->C + (size_t)(ip * I8_MR) * (size_t)N + jp * I8_NR, N);
				}
			}
		}
	}
}

static void v7_run(v7_ctx *c, int t)
{
	const int T = c->T;
	const long totalA = (long)c->M * (long)c->K;
	const long totalB = (long)c->K * (long)c->N;
	const long a0 = totalA * t / T, a1 = totalA * (t + 1) / T;
	const long b0 = totalB * t / T, b1 = totalB * (t + 1) / T;
	float amaxA, amaxB;

	/* phase 1: per-thread max-abs */
	c->partA[t] = i8_amax_abs(c->A + a0, a1 - a0);
	c->partB[t] = i8_amax_abs(c->B + b0, b1 - b0);
	v7_barrier(c);
	amaxA = 0.0f;
	amaxB = 0.0f;
	for (int i = 0; i < T; ++i) {
		if (c->partA[i] > amaxA) amaxA = c->partA[i];
		if (c->partB[i] > amaxB) amaxB = c->partB[i];
	}
	const float scaleA = amaxA / 127.0f, scaleB = amaxB / 127.0f;
	const float invA = amaxA > 0.0f ? 127.0f / amaxA : 0.0f;
	const float invB = amaxB > 0.0f ? 127.0f / amaxB : 0.0f;
	c->scale = scaleA * scaleB;

	/* phase 2: quantise + pack, A panels and B panels split across threads */
	{
		const int ap0 = c->mpan * t / T, ap1 = c->mpan * (t + 1) / T;
		const int bp0 = c->npan * t / T, bp1 = c->npan * (t + 1) / T;
		if (ap1 > ap0)
			i8_quant_pack_a_range(c->M, c->K, c->A, invA, c->kg_total, c->Ap, ap0, ap1);
		if (bp1 > bp0)
			i8_quant_pack_b_range(c->N, c->K, c->B, invB, c->kg_total, c->Bp, bp0, bp1);
	}
	v7_barrier(c);

	/* phase 3: compute over a disjoint A-panel range (multiples of V7_IPB) */
	{
		const int nchunks = (c->mpan + V7_IPB - 1) / V7_IPB;
		const int c0 = nchunks * t / T, c1 = nchunks * (t + 1) / T;
		int ip0 = c0 * V7_IPB;
		int ip1 = c1 * V7_IPB;
		if (ip1 > c->mpan) ip1 = c->mpan;
		if (ip0 < ip1)
			v7_compute_range(c, ip0, ip1);
	}
}

typedef struct {
	v7_ctx *ctx;
	int t;
} v7_arg;

static void *v7_worker(void *p)
{
	v7_arg *a = (v7_arg *)p;
#ifdef __APPLE__
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
	v7_run(a->ctx, a->t);
	return NULL;
}

static int sgemm_v7(int M, int N, int K,
		    const float *A, const float *B, float *C, int nthreads)
{
	v7_ctx ctx;
	int T = nthreads > 0 ? nthreads : mat_mul_arm64_default_threads();
	int rc = 0;

	if (T > V7_MAX_THREADS) T = V7_MAX_THREADS;
	if (T < 1) T = 1;

	memset(&ctx, 0, sizeof(ctx));
	ctx.M = M; ctx.N = N; ctx.K = K;
	ctx.kg_total = (K + 3) / 4;
	ctx.mpan = (M + I8_MR - 1) / I8_MR;
	ctx.npan = (N + I8_NR - 1) / I8_NR;
	ctx.panel_bytes = (size_t)ctx.kg_total * I8_KG_BYTES;
	ctx.A = A; ctx.B = B; ctx.C = C;
	ctx.T = T;

	if (posix_memalign((void **)&ctx.Ap, 64, (size_t)ctx.mpan * ctx.panel_bytes) != 0) return -1;
	if (posix_memalign((void **)&ctx.Bp, 64, (size_t)ctx.npan * ctx.panel_bytes) != 0) {
		free(ctx.Ap);
		return -1;
	}

	if (T == 1) {
		v7_run(&ctx, 0);
	} else {
		pthread_t th[V7_MAX_THREADS];
		v7_arg args[V7_MAX_THREADS];
		unsigned char is_thread[V7_MAX_THREADS];
		pthread_mutex_init(&ctx.mtx, NULL);
		pthread_cond_init(&ctx.cv, NULL);
		for (int i = 1; i < T; ++i) {
			args[i].ctx = &ctx;
			args[i].t = i;
			is_thread[i] = (pthread_create(&th[i], NULL, v7_worker, &args[i]) == 0);
		}
		v7_run(&ctx, 0);
		for (int i = 1; i < T; ++i) {
			if (is_thread[i]) pthread_join(th[i], NULL);
		}
		pthread_mutex_destroy(&ctx.mtx);
		pthread_cond_destroy(&ctx.cv);
	}

	free(ctx.Ap);
	free(ctx.Bp);
	return rc;
}

float **mat_mul_v7_int8_mt(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b, int nthreads)
{
	int n = n_a_rows; /* square matrices, as called by the upstream harness */
	float **m;
	(void)n_a_cols;
	(void)n_b_cols;
	m = mat_out_alloc(n);
	if (!m) return NULL;
	if (sgemm_v7(n, n, n, a, b, m[0], nthreads) != 0) {
		free(m[0]);
		free(m);
		return NULL;
	}
	return m;
}

int mat_mul_v7_effective_threads(int n, int nthreads)
{
	int T = nthreads > 0 ? nthreads : mat_mul_arm64_default_threads();
	(void)n;
	if (T > V7_MAX_THREADS) T = V7_MAX_THREADS;
	return T < 1 ? 1 : T;
}
