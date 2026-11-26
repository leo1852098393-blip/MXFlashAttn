/*
 * Research-only probe #3: where does the bulk copy actually put the data?
 *
 * Probe #2 showed that the bulk copy delivers the right bytes only to the
 * first contiguous run of lanes: with a row-major destination only the
 * first row (16 lanes) was correct, and 48 of 64 lanes read back wrong data.
 * The obvious hypothesis is that the copy writes the lanes of a wavefront to
 * a contiguous region starting at the destination of lane 0, ignoring the
 * per-lane destination addresses.
 *
 * This probe makes that measurable: every lane gets a distinct 16 byte
 * pattern, the whole shared buffer is dumped to global memory, and the
 * driver searches for each pattern.  The reported "landing offset" is the
 * byte offset, relative to the destination of lane 0, where the pattern of
 * lane L was actually found.
 */
#include <mc_runtime.h>
#include <stdint.h>

typedef __NATIVE_VECTOR__(4, int) V4;

static __device__ __forceinline__ void bsm128(void *smem_dst, const void *gmem_src, bool pred) {
  __builtin_mxc_ldg_b128_bsm_predicator((V4 *)smem_dst, (V4 *)gmem_src, 0, true, true, false,
                                        true, pred, 1, MACA_ICMP_EQ);
}

#define TILE_HALVES 128
#define ROW_BYTES_PAD 288
#define DUMP_BYTES 4096

/* destination of lane L: row L/16, column (L%16)*8 halves, row stride 288 B */
static __device__ __forceinline__ int dst_offset(int lane) {
  const int vpr = 8;
  const int vpt = TILE_HALVES / vpr;
  const int row = lane / vpt;
  const int col = (lane - row * vpt) * vpr;
  return row * ROW_BYTES_PAD + col * 2;
}

__global__ void landing_kernel(const uint32_t *__restrict__ gmem, uint32_t *__restrict__ dump,
                               int dump_words) {
  extern __shared__ uint32_t sm[];
  const int t = threadIdx.x;
  const int lane = t % 64;

  for (int i = t; i < DUMP_BYTES / 4; i += 64) sm[i] = 0xDEADBEEFu;
  __builtin_mxc_barrier_inst();

  const uint32_t *src = gmem + (size_t)lane * 4;
  bsm128((char *)sm + dst_offset(lane), src, true);

  __builtin_mxc_arrive_gvmcnt(0);
  __builtin_mxc_barrier_inst();

  for (int i = t; i < dump_words; i += 64) dump[i] = sm[i];
}

extern "C" void bsm_probe_landing(const void *gmem, void *dump, int grid, void *stream) {
  const size_t smem = DUMP_BYTES;
  landing_kernel<<<grid, 64, smem, (mcStream_t)stream>>>((const uint32_t *)gmem,
                                                          (uint32_t *)dump, DUMP_BYTES / 4);
}
