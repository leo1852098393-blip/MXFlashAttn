/**
 * M1 probe: decisive semantics of __builtin_mxc_mma_16x16x16f16.
 *
 * M0 established the *fragment load* pattern (thread t owns a column strip of
 * 4 halves at rows 4*(t/16)+v, column t%16, packed reg0={v0,v1}, reg1={v2,v3})
 * but its reference matching left the *product* and the *accumulator layout*
 * ambiguous.  This probe pins both down:
 *
 *   - two candidate accumulator layouts are written out:
 *       block0: d[j] -> [4*(t/16)+j][t%16]      (row = thread strip, col = lane)
 *       block1: d[j] -> [t%16][4*(t/16)+j]      (transposed)
 *   - the host compares both against 8 candidate products
 *     (X@Y, X@Y^T, X^T@Y, X^T@Y^T and the four with X/Y swapped).
 *
 * The winner defines the kernel contract used by the MMA decode prototype.
 */
#include <mc_runtime.h>
#include <stdint.h>

using V2 = __NATIVE_VECTOR__(2, uint32_t);

__device__ __forceinline__ uint32_t pk2(uint16_t lo, uint16_t hi) {
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

__global__ void mma1_probe_kernel(const uint16_t *X, const uint16_t *Y, float *D) {
  const int t = threadIdx.x;   /* 0..63 */
  const int q = t >> 4;        /* 0..3  */
  const int c = t & 15;        /* 0..15 */

  uint16_t xv[4], yv[4];
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    xv[v] = X[(4 * q + v) * 16 + c];
    yv[v] = Y[(4 * q + v) * 16 + c];
  }
  V2 xf = {pk2(xv[0], xv[1]), pk2(xv[2], xv[3])};
  V2 yf = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])};

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  auto r = __builtin_mxc_mma_16x16x16f16(xf, yf, {acc[0], acc[1], acc[2], acc[3]});
  float d[4] = {(float)r[0], (float)r[1], (float)r[2], (float)r[3]};

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    D[(4 * q + j) * 16 + c] = d[j];              /* block0 */
    D[256 + c * 16 + (4 * q + j)] = d[j];        /* block1 */
  }
}

extern "C" void mma1_probe_run(const void *X, const void *Y, void *D, void *stream) {
  mma1_probe_kernel<<<1, 64, 0, (mcStream_t)stream>>>(
      (const uint16_t *)X, (const uint16_t *)Y, (float *)D);
}
