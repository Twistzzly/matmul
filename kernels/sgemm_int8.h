#ifndef SGEMM_INT8_H
#define SGEMM_INT8_H

#include <stdint.h>
#include <stddef.h>

/*
 * Shared helpers for the INT8 quantised kernels (V6 single-thread, V7
 * multi-thread). Symmetric per-tensor quantisation:
 *
 *   q = round(x * 127 / max|x|)        in int8 [-127, 127]
 *   C[i][j] = (sum_k qA[i][k] * qB[k][j]) * (scaleA * scaleB)
 *
 * Packed layout (MR = NR = 8, k-groups of 4 int8):
 *   A panel (8 rows):  for each k-group: [row0 k0..k3][row1 k0..k3]...[row7 k0..k3]
 *   B panel (8 cols):  for each k-group: [col0 k0..k3][col1 k0..k3]...[col7 k0..k3]
 * Each k-group occupies 32 bytes; missing rows/cols/k values are zero-padded.
 */
#define I8_MR 8
#define I8_NR 8
#define I8_KG_BYTES 32

float i8_amax_abs(const float *x, long n);
void i8_quant_pack_a(int M, int K, const float *A, float inv_scale, int kg_total, int8_t *Ap);
void i8_quant_pack_b(int N, int K, const float *B, float inv_scale, int kg_total, int8_t *Bp);
/* Pack only panels [p0, p1); used by V7 to split packing across threads. */
void i8_quant_pack_a_range(int M, int K, const float *A, float inv_scale, int kg_total, int8_t *Ap, int p0, int p1);
void i8_quant_pack_b_range(int N, int K, const float *B, float inv_scale, int kg_total, int8_t *Bp, int p0, int p1);
void i8_micro_compute(int kg_total, const int8_t *ap, const int8_t *bp, float scale, float tile[8][8]);
void i8_store_tile(int mr, int nr, const float tile[8][8], float *c, int ldc);

#endif
