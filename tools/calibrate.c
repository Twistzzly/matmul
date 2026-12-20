/*
 * Hardware calibration microbenchmarks for the Roofline / CPI analysis.
 *
 *   freq      : effective clock from a 1-cycle dependent integer ADD chain
 *   fma_peak  : sustained FP32 NEON FMA throughput (16 independent chains)
 *   bw_l1/l2/dram : read-only bandwidth with working set 16 KiB / 2 MiB / 128 MiB
 *   copy_dram : read+write copy bandwidth, 64 MiB in + 64 MiB out
 *   triad_dram: 2 reads + 1 write, 3 x 32 MiB
 * Each measurement runs `reps` times and reports the median. Output lines have
 * the form "CAL <name> <key=value ...>"; scripts/bench.py parses them.
 *
 * Uses only public ARMv8 NEON intrinsics. On Apple Silicon worker threads
 * request QOS_CLASS_USER_INTERACTIVE so that they run on performance cores.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <arm_neon.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#define MAX_T 16

static double now_s(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_d(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;
	return (x > y) - (x < y);
}

static double median(double *v, int n)
{
	qsort(v, (size_t)n, sizeof(double), cmp_d);
	return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void set_qos(void)
{
#ifdef __APPLE__
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

/* ---------- frequency: dependent integer ADD chain (latency 1 cycle) ---------- */

typedef struct {
	long iters;
	double ghz;
	unsigned long sink;
} freq_arg;

static void freq_body(long iters, double *ghz, unsigned long *sink)
{
	unsigned long x = 1;
	double t0 = now_s();
	for (long i = 0; i < iters; ++i)
		__asm__ volatile("add %0, %0, #1" : "+r"(x));
	double dt = now_s() - t0;
	*ghz = (double)iters / dt / 1e9;
	*sink ^= x;
}

static void *freq_worker(void *p)
{
	freq_arg *a = (freq_arg *)p;
	set_qos();
	freq_body(a->iters, &a->ghz, &a->sink);
	return NULL;
}

/* ---------- FMA peak: 16 independent float32x4 accumulators ---------- */

static volatile float g_fma_sink[16];

typedef struct {
	long iters;
	double gflops;
} fma_arg;

static void fma_body(long iters, double *gflops)
{
	const float *p = (const float *)g_fma_sink;
	float32x4_t a = vld1q_f32(p), b = vld1q_f32(p + 4);
	float32x4_t c[16];
	for (int i = 0; i < 16; ++i) c[i] = vld1q_f32(p + 8 + 4 * i);
	double t0 = now_s();
	for (long i = 0; i < iters; ++i)
		for (int j = 0; j < 16; ++j) c[j] = vfmaq_f32(c[j], a, b);
	double dt = now_s() - t0;
	float32x4_t s = c[0];
	for (int i = 1; i < 16; ++i) s = vaddq_f32(s, c[i]);
	g_fma_sink[0] = vgetq_lane_f32(s, 0); g_fma_sink[1] = vgetq_lane_f32(s, 1);
	g_fma_sink[2] = vgetq_lane_f32(s, 2); g_fma_sink[3] = vgetq_lane_f32(s, 3);
	*gflops = (double)iters * 16.0 * 4.0 * 2.0 / dt / 1e9;
}

static void *fma_worker(void *p)
{
	fma_arg *a = (fma_arg *)p;
	set_qos();
	fma_body(a->iters, &a->gflops);
	return NULL;
}

/* ---------- memory bandwidth kernels ---------- */

static volatile float g_bw_sink[16];

/* Read-only: 12 independent vector accumulators (48 floats per iteration) so
 * the loop is limited by load ports / memory, not by FP add latency. */
static double bw_read_once(const float *x, size_t nfloats, int passes)
{
	float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
	float32x4_t a4 = vdupq_n_f32(0.0f), a5 = vdupq_n_f32(0.0f), a6 = vdupq_n_f32(0.0f), a7 = vdupq_n_f32(0.0f);
	float32x4_t a8 = vdupq_n_f32(0.0f), a9 = vdupq_n_f32(0.0f), a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
	size_t n = nfloats - nfloats % 48;
	double t0 = now_s();
	for (int p = 0; p < passes; ++p) {
		for (size_t i = 0; i < n; i += 48) {
			a0 = vaddq_f32(a0, vld1q_f32(x + i));
			a1 = vaddq_f32(a1, vld1q_f32(x + i + 4));
			a2 = vaddq_f32(a2, vld1q_f32(x + i + 8));
			a3 = vaddq_f32(a3, vld1q_f32(x + i + 12));
			a4 = vaddq_f32(a4, vld1q_f32(x + i + 16));
			a5 = vaddq_f32(a5, vld1q_f32(x + i + 20));
			a6 = vaddq_f32(a6, vld1q_f32(x + i + 24));
			a7 = vaddq_f32(a7, vld1q_f32(x + i + 28));
			a8 = vaddq_f32(a8, vld1q_f32(x + i + 32));
			a9 = vaddq_f32(a9, vld1q_f32(x + i + 36));
			a10 = vaddq_f32(a10, vld1q_f32(x + i + 40));
			a11 = vaddq_f32(a11, vld1q_f32(x + i + 44));
		}
	}
	double dt = now_s() - t0;
	float32x4_t s = vaddq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)),
				   vaddq_f32(vaddq_f32(a4, a5), vaddq_f32(a6, a7)));
	s = vaddq_f32(s, vaddq_f32(vaddq_f32(vaddq_f32(a8, a9), vaddq_f32(a10, a11)), vdupq_n_f32(0.0f)));
	g_bw_sink[0] = vgetq_lane_f32(s, 0); g_bw_sink[1] = vgetq_lane_f32(s, 1);
	g_bw_sink[2] = vgetq_lane_f32(s, 2); g_bw_sink[3] = vgetq_lane_f32(s, 3);
	return (double)passes * (double)n * 4.0 / dt / 1e9;
}

static double bw_copy_once(float *restrict y, const float *restrict x, size_t nfloats)
{
	size_t n = nfloats & ~(size_t)15;
	double t0 = now_s();
	for (size_t i = 0; i < n; i += 16) {
		vst1q_f32(y + i, vld1q_f32(x + i));
		vst1q_f32(y + i + 4, vld1q_f32(x + i + 4));
		vst1q_f32(y + i + 8, vld1q_f32(x + i + 8));
		vst1q_f32(y + i + 12, vld1q_f32(x + i + 12));
	}
	double dt = now_s() - t0;
	g_bw_sink[0] = y[0] + y[n - 1];
	return 2.0 * (double)n * 4.0 / dt / 1e9;
}

static double bw_triad_once(float *restrict y, const float *restrict x, const float *restrict z, size_t nfloats, float alpha)
{
	size_t n = nfloats & ~(size_t)15;
	const float32x4_t va = vdupq_n_f32(alpha);
	double t0 = now_s();
	for (size_t i = 0; i < n; i += 16) {
		vst1q_f32(y + i, vfmaq_f32(vld1q_f32(x + i), va, vld1q_f32(z + i)));
		vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(x + i + 4), va, vld1q_f32(z + i + 4)));
		vst1q_f32(y + i + 8, vfmaq_f32(vld1q_f32(x + i + 8), va, vld1q_f32(z + i + 8)));
		vst1q_f32(y + i + 12, vfmaq_f32(vld1q_f32(x + i + 12), va, vld1q_f32(z + i + 12)));
	}
	double dt = now_s() - t0;
	g_bw_sink[1] = y[0] + y[n - 1];
	return 3.0 * (double)n * 4.0 / dt / 1e9;
}

typedef struct {
	const float *x;
	size_t nfloats;
	int passes;
	double gbs;
} mt_bw_arg;

static void *mt_bw_worker(void *p)
{
	mt_bw_arg *a = (mt_bw_arg *)p;
	set_qos();
	a->gbs = bw_read_once(a->x, a->nfloats, a->passes);
	return NULL;
}

int main(int argc, char **argv)
{
	const int reps = argc > 1 ? atoi(argv[1]) : 5;
	static const int thread_counts[] = { 1, 2, 4, 6, 10 };
	double v[MAX_T * 8];

	for (int i = 0; i < 16; ++i) g_fma_sink[i] = (float)(i + 1) * 0.001f;

	/* frequency: single worker thread and all 10 threads concurrently */
	for (size_t ti = 0; ti < sizeof(thread_counts) / sizeof(thread_counts[0]); ++ti) {
		int T = thread_counts[ti];
		double all[MAX_T], med_ghz = 0.0;
		for (int r = 0; r < reps; ++r) {
			pthread_t th[MAX_T];
			freq_arg a[MAX_T];
			for (int t = 0; t < T; ++t) {
				a[t].iters = 200000000L; a[t].ghz = 0.0; a[t].sink = 0;
				pthread_create(&th[t], NULL, freq_worker, &a[t]);
			}
			double sum = 0.0, mn = 1e9, mx = 0.0;
			for (int t = 0; t < T; ++t) {
				pthread_join(th[t], NULL);
				all[t] = a[t].ghz;
				sum += a[t].ghz;
				if (a[t].ghz < mn) mn = a[t].ghz;
				if (a[t].ghz > mx) mx = a[t].ghz;
			}
			(void)sum; (void)mn; (void)mx;
			/* per-thread median over reps is not kept per thread; record the
			 * slowest thread's frequency as the conservative clock for T threads */
			double slow = all[0];
			for (int t = 1; t < T; ++t) if (all[t] < slow) slow = all[t];
			v[r] = slow;
		}
		med_ghz = median(v, reps);
		printf("CAL freq_ghz threads=%d value=%.3f\n", T, med_ghz);
	}

	/* FMA peak */
	for (size_t ti = 0; ti < sizeof(thread_counts) / sizeof(thread_counts[0]); ++ti) {
		int T = thread_counts[ti];
		for (int r = 0; r < reps; ++r) {
			pthread_t th[MAX_T];
			fma_arg a[MAX_T];
			for (int t = 0; t < T; ++t) {
				a[t].iters = 40000000L; a[t].gflops = 0.0;
				pthread_create(&th[t], NULL, fma_worker, &a[t]);
			}
			double total = 0.0;
			for (int t = 0; t < T; ++t) {
				pthread_join(th[t], NULL);
				total += a[t].gflops;
			}
			v[r] = total;
		}
		double med = median(v, reps);
		printf("CAL fma_gflops threads=%d value=%.2f per_thread=%.2f\n", T, med, med / T);
	}

	/* read bandwidth: L1 (16 KiB), L2 (2 MiB), DRAM (128 MiB) */
	const size_t big_n = (size_t)32 * 1024 * 1024; /* 128 MiB of float */
	float *buf = NULL;
	if (posix_memalign((void **)&buf, 64, big_n * sizeof(float)) != 0) return 1;
	for (size_t i = 0; i < big_n; ++i) buf[i] = (float)(i & 1023) * 0.001f;

	struct { const char *level; size_t nfloats; int passes; } bw_cfg[3] = {
		{ "L1",   4096,        2000000 },  /* 16 KiB, ~32 GiB read */
		{ "L2",   512 * 1024,  6000    },  /* 2 MiB, ~24 GiB read */
		{ "DRAM", 32 * 1024 * 1024, 24  }, /* 128 MiB, ~3 GiB read */
	};
	for (int c = 0; c < 3; ++c) {
		for (int r = 0; r < reps; ++r)
			v[r] = bw_read_once(buf, bw_cfg[c].nfloats, bw_cfg[c].passes);
		double med = median(v, reps);
		printf("CAL bw_read_gbs level=%s threads=1 size_kb=%zu value=%.1f\n",
		       bw_cfg[c].level, bw_cfg[c].nfloats * 4 / 1024, med);
	}

	/* multi-thread DRAM read bandwidth (disjoint slices of the 128 MiB buffer) */
	for (size_t ti = 0; ti < sizeof(thread_counts) / sizeof(thread_counts[0]); ++ti) {
		int T = thread_counts[ti];
		if (T == 1) continue;
		for (int r = 0; r < reps; ++r) {
			pthread_t th[MAX_T];
			mt_bw_arg a[MAX_T];
			size_t chunk = (big_n / (size_t)T) & ~(size_t)15;
			for (int t = 0; t < T; ++t) {
				a[t].x = buf + (size_t)t * chunk;
				a[t].nfloats = chunk;
				a[t].passes = 24 / T > 0 ? 24 / T : 1;
				a[t].gbs = 0.0;
				pthread_create(&th[t], NULL, mt_bw_worker, &a[t]);
			}
			double total = 0.0;
			for (int t = 0; t < T; ++t) {
				pthread_join(th[t], NULL);
				total += a[t].gbs;
			}
			v[r] = total;
		}
		printf("CAL bw_read_gbs level=DRAM threads=%d size_kb=%zu value=%.1f\n",
		       T, big_n * 4 / 1024, median(v, reps));
	}

	/* copy bandwidth (DRAM: 64 MiB in + 64 MiB out) and triad (3 x 32 MiB) */
	{
		const size_t cn = (size_t)16 * 1024 * 1024; /* 64 MiB */
		float *y = NULL;
		if (posix_memalign((void **)&y, 64, cn * sizeof(float)) != 0) return 1;
		for (size_t i = 0; i < cn; ++i) y[i] = 0.0f;
		for (int r = 0; r < reps; ++r) v[r] = bw_copy_once(y, buf, cn);
		printf("CAL bw_copy_gbs level=DRAM threads=1 size_kb=%zu value=%.1f\n", cn * 4 / 1024, median(v, reps));
		/* triad on 32 MiB per array: x = buf[0..], z = buf[8M..], y = y */
		const size_t tn = (size_t)8 * 1024 * 1024; /* 32 MiB each */
		for (int r = 0; r < reps; ++r) v[r] = bw_triad_once(y, buf, buf + tn, tn, 1.5f);
		printf("CAL bw_triad_gbs level=DRAM threads=1 size_kb=%zu value=%.1f\n", tn * 4 / 1024, median(v, reps));
		free(y);
	}

	/* single-thread measurements on the calling (main) thread   */
	double g = 0.0, ghz = 0.0;
	unsigned long sk = 0;
	freq_body(200000000L, &ghz, &sk);
	printf("CAL freq_ghz threads=1_main value=%.3f\n", ghz);
	fma_body(40000000L, &g);
	printf("CAL fma_gflops threads=1_main value=%.2f per_thread=%.2f\n", g, g);

	free(buf);
	return 0;
}
