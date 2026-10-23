/**
 * mma_cost_kernel.cpp — tensor-core / shuffle / FMA cost model on C500.
 *
 * Purpose: decide whether an MMA-based decode kernel can beat the current
 * scalar+shuffle M1 kernel, *before* investing in the full kernel.
 *
 * Every kernel performs `iters` repetitions of one well defined unit of work
 * so the host can convert total time into ns-per-unit:
 *
 *   MMA_CHAIN   8 dependent MMAs  (QK dim loop, one accumulator)
 *   MMA_INDEP   8 independent MMAs (PV dim loop, 8 accumulators)
 *   SHFL_X16    4 x __shfl_xor_sync_16      (16-lane group, in-group reduce)
 *   SHFL_UP16   4 x __shfl_up_sync_16       (16-lane group shift)
 *   SHFL_BC16   4 x __shfl_sync_16          (16-lane group broadcast)
 *   SHFL_X64    4 x __shfl_xor_sync         (64-lane warp, mask 16)
 *   EXP2        4 x __builtin_exp2f
 *   FMA256      256 independent scalar FMAs (one 16-key x GQ8 x 128-dim QK tile
 *               of scalar work spread over 64 threads)
 *   SMEM_ROW    8 x 8-byte row-strip smem reads  (K fragment pattern)
 *   SMEM_COL    8 x 4 x 2-byte column-strip smem reads (V fragment pattern)
 *   EMPTY       loop overhead baseline
 */
#include <mc_runtime.h>
#include <stdint.h>
#include <math.h>

using V2 = __NATIVE_VECTOR__(2, uint32_t);

#define WARP 64

__global__ void k_empty(float *out, int iters) {
  float x = threadIdx.x;
  for (int it = 0; it < iters; ++it) x = x * 1.0000001f + 1e-9f;
  if (out && threadIdx.x == 0) out[blockIdx.x] = x;
}

__global__ void k_mma_chain(float *out, int iters) {
  const int t = threadIdx.x;
  V2 a = {(uint32_t)(t * 3 + 1), (uint32_t)(t * 5 + 2)};
  V2 b = {(uint32_t)(t * 7 + 3), (uint32_t)(t * 11 + 4)};
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      auto r = __builtin_mxc_mma_16x16x16f16(a, b, {acc[0], acc[1], acc[2], acc[3]});
      acc[0] = (float)r[0]; acc[1] = (float)r[1];
      acc[2] = (float)r[2]; acc[3] = (float)r[3];
    }
  }
  if (out && threadIdx.x == 0) out[blockIdx.x] = acc[0] + acc[1] + acc[2] + acc[3];
}

__global__ void k_mma_indep(float *out, int iters) {
  const int t = threadIdx.x;
  /* The operands must differ per step: eight MMAs with identical
   * operands are folded into one by common subexpression
   * elimination, which silently turns a throughput measurement into a
   * latency measurement. */
  V2 a = {(uint32_t)(t * 3 + 1), (uint32_t)(t * 5 + 2)};
  V2 b = {(uint32_t)(t * 7 + 3), (uint32_t)(t * 11 + 4)};
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      V2 av = {a.x + (uint32_t)s, a.y + (uint32_t)(s * 3)};
      V2 bv = {b.x + (uint32_t)(s * 5), b.y + (uint32_t)s};
      auto r = __builtin_mxc_mma_16x16x16f16(av, bv,
          {acc[s][0], acc[s][1], acc[s][2], acc[s][3]});
      acc[s][0] = (float)r[0]; acc[s][1] = (float)r[1];
      acc[s][2] = (float)r[2]; acc[s][3] = (float)r[3];
    }
  }
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 4; ++j) sum += acc[i][j];
  if (out && threadIdx.x == 0) out[blockIdx.x] = sum;
}

__global__ void k_shfl_x16(float *out, int iters) {
  /* 16-lane butterfly (xor 8) via the explicit-source broadcast form:
   * MACA has no __shfl_xor_sync_16, only __shfl_{up,down,sync}_16. */
  const int lane = threadIdx.x & 15;
  float x = threadIdx.x * 0.5f, y = x + 1.f, z = x + 2.f, w = x + 3.f;
  for (int it = 0; it < iters; ++it) {
    x = __shfl_sync_16((unsigned long long)-1, x, lane ^ 8);
    y = __shfl_sync_16((unsigned long long)-1, y, lane ^ 8);
    z = __shfl_sync_16((unsigned long long)-1, z, lane ^ 8);
    w = __shfl_sync_16((unsigned long long)-1, w, lane ^ 8);
  }
  if (out && threadIdx.x == 0) out[blockIdx.x] = x + y + z + w;
}

__global__ void k_shfl_up16(float *out, int iters) {
  float x = threadIdx.x * 0.5f, y = x + 1.f, z = x + 2.f, w = x + 3.f;
  for (int it = 0; it < iters; ++it) {
    x = __shfl_up_sync_16((unsigned long long)-1, x, 1);
    y = __shfl_up_sync_16((unsigned long long)-1, y, 1);
    z = __shfl_up_sync_16((unsigned long long)-1, z, 1);
    w = __shfl_up_sync_16((unsigned long long)-1, w, 1);
  }
  if (out && threadIdx.x == 0) out[blockIdx.x] = x + y + z + w;
}

__global__ void k_shfl_bc16(float *out, int iters) {
  float x = threadIdx.x * 0.5f, y = x + 1.f, z = x + 2.f, w = x + 3.f;
  for (int it = 0; it < iters; ++it) {
    x = __shfl_sync_16((unsigned long long)-1, x, 3);
    y = __shfl_sync_16((unsigned long long)-1, y, 3);
    z = __shfl_sync_16((unsigned long long)-1, z, 3);
    w = __shfl_sync_16((unsigned long long)-1, w, 3);
  }
  if (out && threadIdx.x == 0) out[blockIdx.x] = x + y + z + w;
}

__global__ void k_shfl_x64(float *out, int iters) {
  float x = threadIdx.x * 0.5f, y = x + 1.f, z = x + 2.f, w = x + 3.f;
  for (int it = 0; it < iters; ++it) {
    x = __shfl_xor_sync((unsigned long long)-1, x, 16);
    y = __shfl_xor_sync((unsigned long long)-1, y, 16);
    z = __shfl_xor_sync((unsigned long long)-1, z, 16);
    w = __shfl_xor_sync((unsigned long long)-1, w, 16);
  }
  if (out && threadIdx.x == 0) out[blockIdx.x] = x + y + z + w;
}

__global__ void k_exp2(float *out, int iters) {
  float x = threadIdx.x * 0.5f, y = x + 1.f, z = x + 2.f, w = x + 3.f;
  for (int it = 0; it < iters; ++it) {
    x = __builtin_exp2f(x); y = __builtin_exp2f(y);
    z = __builtin_exp2f(z); w = __builtin_exp2f(w);
  }
  if (out && threadIdx.x == 0) out[blockIdx.x] = x + y + z + w;
}

__global__ void k_fma256(float *out, int iters) {
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = threadIdx.x * 0.001f + i;
  const float a = 1.0000001f, b = 0.9999999f;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int j = 0; j < 32; ++j) acc[i] = fmaf(acc[i], a, b);
  }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += acc[i];
  if (out && threadIdx.x == 0) out[blockIdx.x] = s;
}

__global__ void k_smem_row(float *out, int iters) {
  extern __shared__ uint16_t sm[];
  const int stride = 132;
  for (int i = threadIdx.x; i < 16 * stride; i += WARP) sm[i] = (uint16_t)i;
  __syncthreads();
  const int t = threadIdx.x;
  const int q = t >> 4, c = t & 15;
  uint32_t sum = 0;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint16_t *row = sm + c * stride + (4 * q + s);
      uint32_t lo = row[0] | ((uint32_t)row[1] << 16);
      uint32_t hi = row[2] | ((uint32_t)row[3] << 16);
      sum += lo ^ hi;
    }
  }
  if (out && threadIdx.x == 0) out[blockIdx.x] = (float)sum;
}

__global__ void k_smem_col(float *out, int iters) {
  extern __shared__ uint16_t sm[];
  const int stride = 132;
  for (int i = threadIdx.x; i < 16 * stride; i += WARP) sm[i] = (uint16_t)i;
  __syncthreads();
  const int t = threadIdx.x;
  const int q = t >> 4, c = t & 15;
  uint32_t sum = 0;
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        uint16_t e = sm[(4 * q + v) * stride + c];
        sum += e;
      }
    }
  }
  if (out && threadIdx.x == 0) out[blockIdx.x] = (float)sum;
}

extern "C" void mma_cost_run(int kind, float *out, int iters, int blocks,
                              void *stream, int smem_bytes) {
  mcStream_t st = (mcStream_t)stream;
  switch (kind) {
    case 0: k_empty<<<blocks, WARP, 0, st>>>(out, iters); break;
    case 1: k_mma_chain<<<blocks, WARP, 0, st>>>(out, iters); break;
    case 2: k_mma_indep<<<blocks, WARP, 0, st>>>(out, iters); break;
    case 3: k_shfl_x16<<<blocks, WARP, 0, st>>>(out, iters); break;
    case 4: k_shfl_up16<<<blocks, WARP, 0, st>>>(out, iters); break;
    case 5: k_shfl_bc16<<<blocks, WARP, 0, st>>>(out, iters); break;
    case 6: k_shfl_x64<<<blocks, WARP, 0, st>>>(out, iters); break;
    case 7: k_exp2<<<blocks, WARP, 0, st>>>(out, iters); break;
    case 8: k_fma256<<<blocks, WARP, 0, st>>>(out, iters); break;
    case 9: k_smem_row<<<blocks, WARP, smem_bytes, st>>>(out, iters); break;
    case 10: k_smem_col<<<blocks, WARP, smem_bytes, st>>>(out, iters); break;
    default: break;
  }
}
