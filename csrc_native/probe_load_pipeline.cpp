/*
 * Research-only probe: the bandwidth ceiling of the paged-KV access pattern.
 *
 * The ceiling work showed that ~82 % of the decode kernel's time is spent in
 * the load / stage / synchronise path, and that the MMA work only accounts
 * for ~18 %.  The open question is therefore not "how fast is the tensor
 * core" but "how fast can this exact access pattern read the KV cache".
 *
 * This probe answers that directly.  It uses the *same* addressing as the
 * decode kernel - paged KV, 16-byte staging loads, the same lane-to-element
 * mapping, the same block table - but it does nothing else: no shared-memory
 * staging, no barrier, no MMA, no output.  The only knob is D, the number of
 * key tiles whose loads are in flight at the same time.
 *
 *   D = 1   one tile (8 x 16-byte loads per thread) in flight: the same
 *           latency exposure the strip diagnostic produces.
 *   D = 8   eight tiles (64 x 16-byte loads per thread) in flight: the
 *           "how far can this pattern go" bound.
 *
 * The sweep over D is what separates "the access pattern is the limit" from
 * "the pipeline is too shallow": if the curve is flat, the pattern itself
 * cannot go faster and the arithmetic side is the only lever; if it rises
 * steeply, a deeper software pipeline is the fix.
 *
 * The probe is a diagnostic.  It computes no attention result.
 */
#include <mc_runtime.h>
#include <stdint.h>

typedef __NATIVE_VECTOR__(4, unsigned int) V4U;

template <int D, int NWARP>
__global__ __launch_bounds__(64 * NWARP) void probe_load_pipeline_kernel(
    const uint16_t *__restrict__ K, const uint16_t *__restrict__ V,
    const int *__restrict__ block_table, const int *__restrict__ seqlens,
    uint32_t *__restrict__ sink, int S, int Hkv, int page_size, int bt_stride,
    int num_splits) {
  const int tid = threadIdx.x;
  const int warp = tid >> 6;
  const int lane = tid & 63;
  const int bid = blockIdx.x;
  const int kvh = blockIdx.y;
  const int sp = (num_splits > 1) ? (int)blockIdx.z : 0;

  /* The probe can reserve the same amount of shared memory as a real CTA.
   * The reservation is a launch parameter, so it decides how many CTAs fit
   * on a PEU without the probe ever touching the memory.  This is the knob
   * that separates "the access pattern is the limit" from "the occupancy is
   * the limit": the same loads with the same warps in flight, only the
   * number of resident CTAs changes. */
  extern __shared__ char probe_smem[];
  (void)probe_smem;

  constexpr int KT = 16;
  constexpr int VPR = 8;              /* halves per staging load            */
  constexpr int VPT = 128 / VPR;      /* load chunks per key row           */
  constexpr int NLD = KT * VPT / 64;  /* loads per thread per tile         */

  const int seq_len = (seqlens != nullptr) ? seqlens[bid] : S;
  const uint16_t *kbase = K + (size_t)kvh * 128;
  const uint16_t *vbase = V + (size_t)kvh * 128;
  const int ntiles = (seq_len + KT - 1) / KT;
  const int tiles_per_split = (ntiles + num_splits - 1) / num_splits;
  const int tile_lo = sp * tiles_per_split;
  const int tile_hi = (tile_lo + tiles_per_split < ntiles)
                          ? (tile_lo + tiles_per_split)
                          : ntiles;
  const int ps_shift = __ffs(page_size) - 1;
  const int bt_base = bid * bt_stride;

  /* page ids of the tiles that are loaded now (0 .. D-1) and of the tile
   * that is fetched one step ahead (D) */
  int pb0[D + 1], pb1[D + 1], rem[D + 1];

  auto load_page = [&](int d, int t) {
    const int k0 = t * KT;
    const int p_lo = k0 >> ps_shift;
    rem[d] = k0 - p_lo * page_size;
    pb0[d] = block_table[bt_base + p_lo];
    pb1[d] = (p_lo + 1 < bt_stride) ? block_table[bt_base + p_lo + 1] : pb0[d];
  };

#pragma unroll
  for (int d = 0; d <= D; ++d) load_page(d, tile_lo + warp + d * NWARP);

  V4U kreg[D][NLD], vreg[D][NLD];
  uint32_t accj[NLD];
#pragma unroll
  for (int j = 0; j < NLD; ++j) accj[j] = 0u;

  int n = tile_lo + warp;
  while (n < tile_hi) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int t = n + d * NWARP;
      if (t < tile_hi) {
#pragma unroll
        for (int j = 0; j < NLD; ++j) {
          const int i = lane + j * 64;
          const int row = i / VPT;
          const int col = (i - row * VPT) * VPR;
          int slot = rem[d] + row;
          int blk = pb0[d];
          if (slot >= page_size) {
            slot -= page_size;
            blk = pb1[d];
          }
          const size_t off =
              ((size_t)blk * page_size + slot) * Hkv * 128 + (size_t)col;
          kreg[d][j] = *(const V4U *)(kbase + off);
          vreg[d][j] = *(const V4U *)(vbase + off);
        }
      }
    }
    /* Every loaded word has to reach the result: otherwise the compiler
     * removes the loads that are not consumed and the probe measures a
     * fraction of the traffic it claims to read. */
#pragma unroll
    for (int d = 0; d < D; ++d) {
#pragma unroll
      for (int j = 0; j < NLD; ++j) {
        accj[j] ^= kreg[d][j].x ^ kreg[d][j].y ^ kreg[d][j].z ^ kreg[d][j].w;
        accj[j] ^= vreg[d][j].x ^ vreg[d][j].y ^ vreg[d][j].z ^ vreg[d][j].w;
      }
    }
    /* rotate the page ids and fetch the next one: the load for tile
     * n + D*NWARP is issued at the end of this iteration, so its latency is
     * hidden by the next iteration, exactly like the decode kernel does */
#pragma unroll
    for (int d = 0; d < D; ++d) {
      pb0[d] = pb0[d + 1];
      pb1[d] = pb1[d + 1];
      rem[d] = rem[d + 1];
    }
    load_page(D, n + D * NWARP);
    n += D * NWARP;
  }

  uint32_t acc = 0u;
#pragma unroll
  for (int j = 0; j < NLD; ++j) acc ^= accj[j];
  sink[(((size_t)blockIdx.z * gridDim.y + kvh) * gridDim.x + bid) * (64 * NWARP) +
       (size_t)tid] = acc;
}

extern "C" void probe_load_pipeline_run(const void *K, const void *V,
                                        const void *block_table,
                                        const void *seqlens, void *sink, int B,
                                        int S, int Hkv, int page_size,
                                        int bt_stride, int num_splits,
                                        int depth, int nwarp, int smem_bytes,
                                        void *stream) {
  dim3 grid(B, Hkv, num_splits);
#define LAUNCH(D, W)                                                          \
  probe_load_pipeline_kernel<D, W>                                            \
      <<<grid, 64 * W, (size_t)smem_bytes, (mcStream_t)stream>>>(            \
          (const uint16_t *)K, (const uint16_t *)V,                           \
          (const int *)block_table, (const int *)seqlens,                     \
          (uint32_t *)sink, S, Hkv, page_size, bt_stride, num_splits);
#define BY_DEPTH(W)                                                           \
  switch (depth) {                                                            \
    case 1: LAUNCH(1, W) break;                                               \
    case 2: LAUNCH(2, W) break;                                               \
    case 4: LAUNCH(4, W) break;                                               \
    case 8: LAUNCH(8, W) break;                                               \
    default: break;                                                            \
  }
  switch (nwarp) {
    case 1: BY_DEPTH(1) break;
    case 2: BY_DEPTH(2) break;
    case 3: BY_DEPTH(3) break;
    case 4: BY_DEPTH(4) break;
    case 6: BY_DEPTH(6) break;
    default: break;
  }
#undef BY_DEPTH
#undef LAUNCH
}
