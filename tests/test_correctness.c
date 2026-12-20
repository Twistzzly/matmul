/*
 * Correctness tests for the ARM64 kernels added in this fork.
 *
 * For every implemented algorithm and a set of square sizes (including sizes
 * that are not multiples of any micro-kernel tile) the result is compared with
 * a double-precision reference GEMM. The report metric is the relative
 * Frobenius norm of the difference.
 *
 * tolerance: 1e-5 for FP32 kernels (rounding-order differences only),
 *            1e-2 for quantised INT8 kernels (quantisation noise).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "kernels/sgemm_arm64.h"

static unsigned long long rng_state = 0x9e3779b97f4a7c15ULL;

static double rng_uniform(void)
{
	/* splitmix64 -> uniform in [-1, 1) */
	unsigned long long z = (rng_state += 0x9e3779b97f4a7c15ULL);
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	z ^= z >> 31;
	return ((double)(z >> 11) / (double)(1ULL << 53)) * 2.0 - 1.0;
}

static void ref_gemm(int n, const double *restrict a, const double *restrict b, double *restrict c)
{
	for (int i = 0; i < n; ++i) {
		const double *ai = a + (size_t)i * (size_t)n;
		double *ci = c + (size_t)i * (size_t)n;
		for (int j = 0; j < n; ++j)
			ci[j] = 0.0;
		for (int k = 0; k < n; ++k) {
			const double aik = ai[k];
			const double *bk = b + (size_t)k * (size_t)n;
			for (int j = 0; j < n; ++j)
				ci[j] += aik * bk[j];
		}
	}
}

static double rel_fro_error(const float *got, const double *ref, long len, double *max_abs)
{
	double num = 0.0, den = 0.0, mx = 0.0;
	for (long i = 0; i < len; ++i) {
		double d = (double)got[i] - ref[i];
		if (d != d) return INFINITY;
		num += d * d;
		den += ref[i] * ref[i];
		if (fabs(d) > mx) mx = fabs(d);
	}
	*max_abs = mx;
	return sqrt(num / (den > 0.0 ? den : 1.0));
}

int main(void)
{
	static const int sizes[] = { 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65,
				     127, 128, 129, 255, 256, 257, 384, 512 };
	const int n_sizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
	const int n_algos = MAT_MUL_ARM64_LAST - MAT_MUL_ARM64_FIRST + 1;
	int failures = 0, checks = 0;

	for (int algo = MAT_MUL_ARM64_FIRST; algo <= MAT_MUL_ARM64_LAST; ++algo) {
		if (!mat_mul_arm64_valid(algo)) continue;
		double tol = mat_mul_arm64_is_quantized(algo) ? 1e-2 : 1e-5;
		double worst_rel = 0.0, worst_abs = 0.0;
		int worst_n = 0;
		int algo_fail = 0;

		for (int si = 0; si < n_sizes; ++si) {
			int n = sizes[si];
			long len = (long)n * (long)n;
			float *a = (float *)malloc(sizeof(float) * (size_t)len);
			float *b = (float *)malloc(sizeof(float) * (size_t)len);
			double *ad = (double *)malloc(sizeof(double) * (size_t)len);
			double *bd = (double *)malloc(sizeof(double) * (size_t)len);
			double *ref = (double *)malloc(sizeof(double) * (size_t)len);
			if (!a || !b || !ad || !bd || !ref) {
				fprintf(stderr, "out of memory\n");
				return 2;
			}
			rng_state = 0x9e3779b97f4a7c15ULL ^ ((unsigned long long)n << 32) ^ (unsigned long long)algo;
			for (long i = 0; i < len; ++i) {
				double v = rng_uniform();
				a[i] = (float)v;
				v = rng_uniform();
				b[i] = (float)v;
			}
			for (long i = 0; i < len; ++i) {
				ad[i] = (double)a[i];
				bd[i] = (double)b[i];
			}
			ref_gemm(n, ad, bd, ref);
			free(ad);
			free(bd);

			/* nthreads = 0 (default/auto) and 3 (odd split path for MT kernels) */
			for (int pass = 0; pass < 2; ++pass) {
				int nthreads = pass == 0 ? 0 : 3;
				float **m = mat_mul_arm64(algo, n, a, b, nthreads);
				++checks;
				if (!m) {
					printf("FAIL algo=%d n=%d threads=%d: returned NULL\n", algo, n, nthreads);
					++failures;
					++algo_fail;
					continue;
				}
				double max_abs = 0.0;
				double rel = rel_fro_error(m[0], ref, len, &max_abs);
				if (rel > worst_rel) {
					worst_rel = rel;
					worst_abs = max_abs;
					worst_n = n;
				}
				if (!(rel <= tol)) {
					printf("FAIL algo=%d n=%d threads=%d rel_fro=%.3e max_abs=%.3e tol=%g\n",
					       algo, n, nthreads, rel, max_abs, tol);
					++failures;
					++algo_fail;
				}
				free(m[0]);
				free(m);
			}
			free(a);
			free(b);
			free(ref);
		}
		printf("%s algo=%d: %s (worst rel_fro=%.3e, max_abs=%.3e at n=%d, tol=%g)\n",
		       algo_fail ? "FAIL" : "PASS", algo, algo_fail ? "FAILED" : "ok",
		       worst_rel, worst_abs, worst_n, tol);
	}
	(void)n_algos;
	printf("Summary: %d checks, %d failures\n", checks, failures);
	return failures ? 1 : 0;
}
