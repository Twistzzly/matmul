#ifndef SGEMM_INTERNAL_H
#define SGEMM_INTERNAL_H

#include <stdlib.h>

/*
 * Allocate the output matrix in the same row-major layout as the upstream
 * mat_init(): a float** whose rows alias one contiguous, zero-initialised
 * n x n block. The zero initialisation lets the micro-kernels accumulate
 * partial products directly into the output block.
 */
static inline float **mat_out_alloc(int n)
{
	float **m = (float **)malloc((size_t)n * sizeof(float *));
	if (!m) return NULL;
	m[0] = (float *)calloc((size_t)n * (size_t)n, sizeof(float));
	if (!m[0]) {
		free(m);
		return NULL;
	}
	for (int i = 1; i < n; ++i)
		m[i] = m[0] + (size_t)i * (size_t)n;
	return m;
}

#endif
