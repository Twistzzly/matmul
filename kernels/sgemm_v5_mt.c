/*
 * V5 (algo 12): multi-threaded SGEMM, single process, shared address space.
 *
 * V4 is already compute-bound on one P-core (~129 GFLOP/s, ~92% of the
 * measured FMA peak), so the only way forward is to use more cores. V5 splits
 * the rows of C into T contiguous ranges aligned to the 8-row micro-panels,
 * spawns T-1 POSIX threads and lets the calling thread compute range 0. Each
 * worker calls sgemm_v4_rows() on its own row range; A rows and C rows are
 * disjoint, so there is no data sharing other than read-only B, and no
 * synchronisation is needed after pthread_join().
 *
 * On Apple Silicon the scheduler decides which cluster runs a thread, so each
 * worker requests QOS_CLASS_USER_INTERACTIVE, which biases it to the four
 * performance cores; -t N (or MATMUL_TEST via the harness) can raise T to
 * include efficiency cores for the scaling study.
 */
#include <stdlib.h>
#include <pthread.h>
#include "sgemm_arm64.h"
#include "sgemm_internal.h"
#include "sgemm_v4_tuned.h"

#ifdef __APPLE__
#include <pthread/qos.h>
#endif

#define V5_MAX_THREADS 64
#define V5_ROW_ALIGN 8

typedef struct {
	int m0, m1, N, K;
	const float *A;
	const float *B;
	float *C;
	int status;
} v5_arg;

static void *v5_worker(void *p)
{
	v5_arg *a = (v5_arg *)p;
#ifdef __APPLE__
	/* Request a performance-core slot before doing any work. */
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
	a->status = sgemm_v4_rows(a->m0, a->m1, a->N, a->K, a->A, a->B, a->C);
	return NULL;
}

/* Rows per thread: ceil(M/T) rounded up to the 8-row panel size. */
static int v5_rows_per_thread(int M, int T)
{
	int rows = (M + T - 1) / T;
	rows = (rows + V5_ROW_ALIGN - 1) / V5_ROW_ALIGN * V5_ROW_ALIGN;
	return rows < V5_ROW_ALIGN ? V5_ROW_ALIGN : rows;
}

/* Number of threads that actually receive rows for an M-row problem. */
static int v5_effective_threads(int M, int T)
{
	int rows = v5_rows_per_thread(M, T);
	int used = (M + rows - 1) / rows;
	return used < 1 ? 1 : used;
}

static int sgemm_v5(int M, int N, int K,
		    const float *restrict A, const float *restrict B, float *restrict C, int nthreads)
{
	int T = nthreads > 0 ? nthreads : mat_mul_arm64_default_threads();
	int rows, launched = 0, i, rc = 0;
	pthread_t th[V5_MAX_THREADS];
	v5_arg args[V5_MAX_THREADS];
	unsigned char is_thread[V5_MAX_THREADS];

	if (T > V5_MAX_THREADS) T = V5_MAX_THREADS;
	if (T <= 1) return sgemm_v4_rows(0, M, N, K, A, B, C);

	rows = v5_rows_per_thread(M, T);
	for (i = 0; i < T; ++i) {
		int m0 = i * rows;
		int m1 = m0 + rows;
		if (m0 >= M) break;
		if (m1 > M) m1 = M;
		args[i].m0 = m0; args[i].m1 = m1;
		args[i].N = N; args[i].K = K;
		args[i].A = A; args[i].B = B; args[i].C = C;
		args[i].status = -1;
		is_thread[i] = 0;
		launched = i + 1;
	}
	if (launched <= 1) return sgemm_v4_rows(0, M, N, K, A, B, C);

	/* Start workers 1..launched-1 first, then compute range 0 here. */
	for (i = 1; i < launched; ++i) {
		if (pthread_create(&th[i], NULL, v5_worker, &args[i]) == 0)
			is_thread[i] = 1;
		else
			args[i].status = sgemm_v4_rows(args[i].m0, args[i].m1, N, K, A, B, C);
	}
	args[0].status = sgemm_v4_rows(args[0].m0, args[0].m1, N, K, A, B, C);
	for (i = 1; i < launched; ++i) {
		if (is_thread[i]) pthread_join(th[i], NULL);
		if (args[i].status != 0) rc = -1;
	}
	if (args[0].status != 0) rc = -1;
	return rc;
}

float **mat_mul_v5_mt(int n_a_rows, int n_a_cols, const float *a, int n_b_cols, const float *b, int nthreads)
{
	int n = n_a_rows; /* square matrices, as called by the upstream harness */
	float **m;
	(void)n_a_cols;
	(void)n_b_cols;
	m = mat_out_alloc(n);
	if (!m) return NULL;
	if (sgemm_v5(n, n, n, a, b, m[0], nthreads) != 0) {
		free(m[0]);
		free(m);
		return NULL;
	}
	return m;
}

int mat_mul_v5_effective_threads(int n, int nthreads)
{
	int T = nthreads > 0 ? nthreads : mat_mul_arm64_default_threads();
	if (T > V5_MAX_THREADS) T = V5_MAX_THREADS;
	if (T <= 1) return 1;
	return v5_effective_threads(n, T);
}
