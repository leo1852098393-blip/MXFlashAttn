/*
 * Research-only probe #6: what does a bulk copy cost compared with the
 * register-staged path?
 *
 * The v4 decode kernel stages a KV tile by loading 16 bytes per thread into
 * a vector register and storing them to shared memory.  The bulk copy does
 * the same transfer in one instruction, but it forces the tile to be
 * contiguous, which in turn decides the source pattern:
 *
 *   PAT_ROW    the tile is stored row major, so one instruction reads four
 *              complete key rows: four 256 byte requests, fully coalesced.
 *              The MMA read of that layout has a 16 way bank conflict.
 *
 *   PAT_BLOCK  the tile is stored column block first, which keeps the MMA
 *              read conflict free, but one instruction then reads 128 bytes
 *              from each of the sixteen key rows: twice as many requests.
 *
 *   PAT_LDST   the v4 path: 16 byte global load into a register, 16 byte
 *              store to shared memory.
 *
 * The probe measures the achieved bandwidth of the three paths on the same
 * data, with the same number of bytes and the same shared memory geometry.
 */
#include <mc_runtime.h>
#include <stdint.h>

typedef __NATIVE_VECTOR__(4, int) V4;

static __device__ __forceinline__ void bsm128(void *smem_dst, const void *gmem_src, bool pred) {
  __builtin_mxc_ldg_b128_bsm_predicator((V4 *)smem_dst, (V4 *)gmem_src, 0, true, true, false,
                                        true, pred, 1, MACA_ICMP_EQ);
}

#define TILE_BYTES 4096          /* 16 keys * 128 halves                       */
#define BLOCK_BYTES 1024         /* what one bulk copy instruction writes      */
#define NLD 4                    /* copy instructions per tile, head_dim 128   */
#define TILE_KEYS 16
#define TILE_BLOCKS 16           /* 16 blocks of 8 halves per key row           */

template <int PATTERN>
__global__ void copybench_kernel(const uint16_t *__restrict__ gmem, unsigned long long *__restrict__ out,
                                  long long iters) {
  extern __shared__ uint16_t sm[];
  const int t = threadIdx.x;
  const int lane = t % 64;
  const int warp = t / 64;
  uint16_t *tile = (uint16_t *)((char *)sm + (size_t)warp * TILE_BYTES);

  const uint16_t *src_tile = gmem + (size_t)warp * TILE_BYTES;

  /* one touch of the shared tile keeps the copy from being optimised away */
  int sink = 0;

  const long long t0 = clock64();
  for (long long it = 0; it < iters; ++it) {
    const uint16_t *src = src_tile + (size_t)it * TILE_BYTES;
    if constexpr (PATTERN == 0) {
      /* row major source: four complete key rows per instruction */
#pragma unroll
      for (int j = 0; j < NLD; ++j) {
        const int key = j * 4 + (lane >> 4);
        const int blk = lane & 15;
        bsm128((char *)tile + j * BLOCK_BYTES, (const char *)src + (size_t)key * 256 + blk * 16,
               true);
      }
      __builtin_mxc_arrive_gvmcnt(0);
    } else if constexpr (PATTERN == 1) {
      /* block major source: 128 bytes from each of the sixteen key rows */
#pragma unroll
      for (int j = 0; j < NLD; ++j) {
        const int key = lane & 15;
        const int blk = j * 4 + (lane >> 4);
        bsm128((char *)tile + j * BLOCK_BYTES, (const char *)src + (size_t)key * 256 + blk * 16,
               true);
      }
      __builtin_mxc_arrive_gvmcnt(0);
    } else {
      /* the v4 path: 16 byte global load into a register, then a shared store */
      V4 *dst = (V4 *)tile;
      const V4 *g = (const V4 *)src;
#pragma unroll
      for (int j = 0; j < NLD; ++j) {
        const int key = j * 4 + (lane >> 4);
        const int blk = lane & 15;
        const V4 v = g[(size_t)key * 16 + blk];
        dst[(size_t)j * 64 + lane] = v;
      }
    }
    sink += tile[lane];
  }
  const long long t1 = clock64();

  if (lane == 0) out[(size_t)warp] = (unsigned long long)(t1 - t0);
  if (lane == 1) out[(size_t)warp + 32] = (unsigned long long)sink;
}

extern "C" void bsm_probe_copybench(const void *gmem, void *out, int pattern, int warps,
                                     long long iters, int grid, void *stream) {
  const size_t smem = (size_t)warps * TILE_BYTES;
  switch (pattern) {
    case 0:
      copybench_kernel<0><<<grid, 64 * warps, smem, (mcStream_t)stream>>>(
          (const uint16_t *)gmem, (unsigned long long *)out, iters);
      break;
    case 1:
      copybench_kernel<1><<<grid, 64 * warps, smem, (mcStream_t)stream>>>(
          (const uint16_t *)gmem, (unsigned long long *)out, iters);
      break;
    case 2:
      copybench_kernel<2><<<grid, 64 * warps, smem, (mcStream_t)stream>>>(
          (const uint16_t *)gmem, (unsigned long long *)out, iters);
      break;
    default:
      break;
  }
}
