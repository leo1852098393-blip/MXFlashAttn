/*
 * Research-only probe #2 for the MACA bulk shared-memory copy primitive.
 *
 * Probe #1 established that a copy with a false predicate zeroes the
 * destination and that `__builtin_mxc_arrive_gvmcnt(N)` waits until at most N
 * copies are still outstanding.  Both of those probes used one destination
 * pattern: the 64 lanes of the warp wrote 16 bytes each, contiguously.
 *
 * The v6 decode kernel uses a different pattern.  The KV tile is stored
 * row-major with a padded stride (STRIDE = D + 16 halves), so the lane that
 * copies row `r` writes at byte offset `r * STRIDE * 2`.  For head_dim 128 the
 * tile is 16 rows of 256 bytes with a stride of 288 bytes, which means the 32
 * lanes of one wavefront write to
 *
 *     lanes  0.. 7 -> bytes    0..127
 *     lanes  8..15 -> bytes  128..255
 *     lanes 16..23 -> bytes  288..415     <- crosses the 256 byte boundary
 *     lanes 24..31 -> bytes  416..543
 *
 * i.e. the addresses of one wavefront are neither contiguous nor aligned to a
 * 128 byte segment.  A plain 16 byte store handles that, but a dedicated bulk
 * copy engine may assume that the lanes of a wavefront cover a contiguous
 * region.  The v6 kernel produced wrong results with the bulk copy and
 * correct results with a plain 16 byte store, so this probe asks the question
 * directly: does the bulk copy deliver the right bytes for a destination
 * pattern that is not wavefront-contiguous?
 *
 * Destination patterns, all with the same source:
 *
 *   PAT_CONTIG   lane L writes byte 16 * L            (probe #1's pattern)
 *   PAT_ROWPAD   lane L writes row L/16, column L%16  (the v6 pattern)
 *   PAT_ALIGNED  the same, but the row stride is 128-byte aligned
 *
 * The kernel is also instantiated with several warps per block, each warp
 * copying its own tile into its own region, to see whether concurrent warps
 * change the outcome.
 *
 * This translation unit is not linked into any MXFlashAttn runtime.
 */
#include <mc_runtime.h>
#include <stdint.h>

typedef __NATIVE_VECTOR__(4, int) V4;

static __device__ __forceinline__ void bsm128(void *smem_dst, const void *gmem_src, bool pred) {
  __builtin_mxc_ldg_b128_bsm_predicator((V4 *)smem_dst, (V4 *)gmem_src, 0, true, true, false,
                                        true, pred, 1, MACA_ICMP_EQ);
}

#define PAT_CONTIG 0
#define PAT_ROWPAD 1
#define PAT_ALIGNED 2
#define TILE_HALVES 128            /* head_dim 128                                  */
#define ROW_BYTES_PAD 288          /* (128 + 16) halves * 2 bytes                   */
#define ROW_BYTES_ALIGNED 384      /* a multiple of 128 bytes                       */

/* The destination byte offset of lane `lane` inside one tile. */
static __device__ __forceinline__ int dst_offset(int pattern, int lane, int stride_bytes) {
  if (pattern == PAT_CONTIG) return lane * 16;
  const int vpr = 8;                       /* halves per 16 byte copy      */
  const int vpt = TILE_HALVES / vpr;       /* copies per row              */
  const int row = lane / vpt;
  const int col = (lane - row * vpt) * vpr;
  return row * stride_bytes + col * 2;
}

/* ---- the mixed predicate -------------------------------------------------
 *
 * The decode kernel copies a key tile whose last tile is only partly valid:
 * some lanes of the copy are masked off while the others are not.  The bulk
 * copy writes a contiguous block, so the question is whether a masked-off
 * lane still gets its 16 bytes zeroed, and whether the lanes that are not
 * masked off keep their own data.
 *
 * Lanes 0..31 copy with a true predicate, lanes 32..63 with a false one.
 */
__global__ void mixed_kernel(const uint32_t *__restrict__ gmem, uint32_t *__restrict__ out) {
  extern __shared__ uint32_t sm[];
  const int t = threadIdx.x;
  const int lane = t % 64;

  for (int i = t; i < 256; i += 64) sm[i] = 0xDEADBEEFu;
  __builtin_mxc_barrier_inst();

  const uint32_t *src = gmem + (size_t)lane * 4;
  bsm128((char *)sm + lane * 16, src, lane < 32);

  __builtin_mxc_arrive_gvmcnt(0);
  __builtin_mxc_barrier_inst();

  for (int i = t; i < 256; i += 64) out[i] = sm[i];
}

extern "C" void bsm_probe_mixed(const void *gmem, void *out, int grid, void *stream) {
  mixed_kernel<<<grid, 64, 1024, (mcStream_t)stream>>>((const uint32_t *)gmem, (uint32_t *)out);
}

template <int PATTERN, int WARPS>
__global__ void pattern_kernel(const uint32_t *__restrict__ gmem, uint32_t *__restrict__ out,
                               int stride_bytes) {
  extern __shared__ uint32_t sm[];
  const int t = threadIdx.x;
  const int warp = t / 64;
  const int lane = t % 64;

  /* every warp owns one tile, placed after the others */
  const int tile_bytes = 16 * stride_bytes;
  char *tile = (char *)sm + (size_t)warp * tile_bytes;

  /* sentinel, so that a missing write is distinguishable from a wrong write */
  for (int i = t * 4; i < tile_bytes / 4; i += 64 * WARPS) {
    ((uint32_t *)tile)[i] = 0xDEADBEEFu;
  }
  __builtin_mxc_barrier_inst();

  /* the source of every lane is a distinct 16 byte chunk */
  const uint32_t *src = gmem + (size_t)warp * 64 * 4 + (size_t)lane * 4;
  bsm128(tile + dst_offset(PATTERN, lane, stride_bytes), src, true);

  __builtin_mxc_arrive_gvmcnt(0);
  __builtin_mxc_barrier_inst();

  const uint32_t *got = (const uint32_t *)(tile + dst_offset(PATTERN, lane, stride_bytes));
  const uint32_t *exp = src;
  int bad = 0;
  for (int i = 0; i < 4; ++i) {
    if (got[i] != exp[i]) bad = 1;
  }
  out[t] = (uint32_t)bad;
}

extern "C" void bsm_probe_pattern(const void *gmem, void *out, int pattern, int warps, int grid,
                                  void *stream) {
  const int stride = (pattern == PAT_ALIGNED) ? ROW_BYTES_ALIGNED : ROW_BYTES_PAD;
  const size_t smem = (size_t)warps * 16 * stride;
  switch (pattern * 16 + warps) {
#define PROBE_CASE(P, W)                                                                     \
  case P * 16 + W:                                                                           \
    pattern_kernel<P, W><<<grid, 64 * W, smem, (mcStream_t)stream>>>(                        \
        (const uint32_t *)gmem, (uint32_t *)out, stride);                                    \
    break;
    PROBE_CASE(PAT_CONTIG, 1) PROBE_CASE(PAT_CONTIG, 2) PROBE_CASE(PAT_CONTIG, 3)
    PROBE_CASE(PAT_ROWPAD, 1) PROBE_CASE(PAT_ROWPAD, 2) PROBE_CASE(PAT_ROWPAD, 3)
    PROBE_CASE(PAT_ALIGNED, 1) PROBE_CASE(PAT_ALIGNED, 2) PROBE_CASE(PAT_ALIGNED, 3)
#undef PROBE_CASE
    default: break;
  }
}
