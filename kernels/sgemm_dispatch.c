/*
 * Dispatcher for the ARM64 kernels added in this fork.
 */
#include <stdlib.h>
#include "sgemm_arm64.h"

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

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
	(void)algo;
	return 0;
}

int mat_mul_arm64_is_quantized(int algo)
{
	(void)algo;
	return 0;
}

int mat_mul_arm64_threads(int algo, int nthreads)
{
	(void)algo;
	return nthreads > 0 ? nthreads : 1;
}

float **mat_mul_arm64(int algo, int n, const float *a, const float *b, int nthreads)
{
	(void)algo; (void)n; (void)a; (void)b; (void)nthreads;
	return NULL;
}

void mat_mul_arm64_usage(FILE *fp)
{
	(void)fp;
}
