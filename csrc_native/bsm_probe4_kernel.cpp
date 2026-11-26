/*
 * Research-only probe #4: does the contiguity of the bulk copy continue
 * across several copy instructions?
 *
 * Probe #3 measured that the bulk copy writes the 64 lanes of a warp as one
 * contiguous 1024 byte block that starts at the destination of lane 0: the
 * per-lane destination addresses are ignored.  The v6 decode kernel issues
 * NLD copy instructions per tile (NLD = 4 for head_dim 128, 2 for head_dim
 * 64), so the fix that the finding suggests -- a shared tile without row
 * padding -- only works if the hardware continues the contiguous block from
 * one instruction to the next.
 *
 * Two modes are measured:
 *
 *   mode 0  every instruction uses the same destination base
 *   mode 1  instruction j uses the destination base + j * 1024 bytes
 *
 * In both modes instruction j copies a distinct 16 byte pattern into every
 * lane, so the driver can find out where each (instruction, lane) pair ended
 * up.
 */
#include <mc_runtime.h>
#include <stdint.h>

typedef __NATIVE_VECTOR__(4, int) V4;

static __device__ __forceinline__ void bsm128(void *smem_dst, const void *gmem_src, bool pred) {
  __builtin_mxc_ldg_b128_bsm_predicator((V4 *)smem_dst, (V4 *)gmem_src, 0, true, true, false,
                                        true, pred, 1, MACA_ICMP_EQ);
}

#define DUMP_BYTES 8192
#define BLOCK_BYTES 1024

template <int G>
__global__ void multi_kernel(const uint32_t *__restrict__ gmem, uint32_t *__restrict__ dump,
                              int dump_words, int mode) {
  extern __shared__ uint32_t sm[];
  const int t = threadIdx.x;
  const int lane = t % 64;

  for (int i = t; i < DUMP_BYTES / 4; i += 64) sm[i] = 0xDEADBEEFu;
  __builtin_mxc_barrier_inst();

#pragma unroll
  for (int j = 0; j < G; ++j) {
    const uint32_t *src = gmem + (size_t)j * 64 * 4 + (size_t)lane * 4;
    char *dst = (char *)sm;
    if (mode == 1) dst += (size_t)j * BLOCK_BYTES;
    bsm128(dst, src, true);
  }

  __builtin_mxc_arrive_gvmcnt(0);
  __builtin_mxc_barrier_inst();

  for (int i = t; i < dump_words; i += 64) dump[i] = sm[i];
}

extern "C" void bsm_probe_multi(const void *gmem, void *dump, int g, int mode, int grid,
                                 void *stream) {
  const size_t smem = DUMP_BYTES;
#define PROBE_CASE(G)                                                                       \
  case G:                                                                                   \
    multi_kernel<G><<<grid, 64, smem, (mcStream_t)stream>>>((const uint32_t *)gmem,           \
                                                              (uint32_t *)dump,              \
                                                              DUMP_BYTES / 4, mode);         \
    break;
  switch (g) {
    PROBE_CASE(1) PROBE_CASE(2) PROBE_CASE(3) PROBE_CASE(4) PROBE_CASE(8)
    default: break;
  }
#undef PROBE_CASE
}
