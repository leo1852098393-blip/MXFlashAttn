/*
 * Research-only probe: where does the decode kernel's time actually go?
 *
 * The decode kernel and the load probe measure two very different numbers:
 *
 *   load probe (global -> register -> consume)          1595 GB/s
 *   decode kernel (global -> register -> shared -> MMA)   857 GB/s
 *
 * The gap is not explained by the arithmetic: the time-budget ablation shows
 * that removing every MMA and every softmax only buys 944 GB/s, so the shared
 * staging path - not the tensor core - carries most of the difference.  But the
 * strip diagnostic that produced that number also removed the only work that
 * could hide the memory latency, so it cannot separate "the staging is
 * expensive" from "the staging has nothing to hide the latency behind".
 *
 * This probe closes that gap by walking the kernel's own pipeline one stage at
 * a time.  Every mode uses the kernel's addressing (paged KV, block table,
 * 16-byte staging loads, the same lane-to-element mapping), the same shared
 * layout (KT=16 keys, STRIDE=D+16 halves) and the same grid, and they differ
 * only in what they do with the loaded tile:
 *
 *   MODE_LOAD       load into registers, consume the registers
 *   MODE_STORE      load, store the tile into shared memory, consume
 *   MODE_STORE_RB   load, store, barrier, read the tile back, consume
 *   MODE_PIPE       the kernel's own pipeline: the next tile is loaded before
 *                   the current tile is read, the store happens after the read
 *   MODE_PIPE_FRAG  MODE_PIPE with the kernel's real fragment reads (8 x 8-byte
 *                   K fragments + 32 x 2-byte V fragments per thread and tile)
 *
 * The difference between consecutive modes is the cost of that stage; the
 * difference between MODE_PIPE_FRAG and the decode kernel is the arithmetic.
 *
 * The probe is a diagnostic.  It computes no attention result.
 */
#include <mc_runtime.h>
#include <stdint.h>
#include <string.h>

typedef __NATIVE_VECTOR__(4, unsigned int) V4U;
using V2 = __NATIVE_VECTOR__(2, uint32_t);
#define FULL_MASK64 ((unsigned long long)-1)

#define MODE_LOAD 0
#define MODE_STORE 1
#define MODE_STORE_RB 2
#define MODE_PIPE 3
#define MODE_PIPE_FRAG 4
#define MODE_PIPE_MMA 5
#define MODE_PIPE_FULL 6
#define MODE_PIPE_KERNEL_STAGING 7

template <int MODE, int NWARP>
__global__ __launch_bounds__(64 * NWARP) void probe_stage_kernel(
    const uint16_t *__restrict__ K, const uint16_t *__restrict__ V,
    const int *__restrict__ block_table, const int *__restrict__ seqlens,
    uint32_t *__restrict__ sink, int S, int Hkv, int page_size, int bt_stride,
    int num_splits) {
  constexpr int KT = 16;            /* keys per tile                          */
  constexpr int D = 128;            /* head dim                               */
  constexpr int VPR = 8;            /* halves per staging load                */
  constexpr int VPT = D / VPR;      /* load chunks per key row                */
  constexpr int NLD = KT * VPT / 64; /* loads per thread per tile              */
  constexpr int STRIDE = D + 16;    /* shared row stride (halves)             */
  constexpr int DT = D / 16;        /* dim tiles                              */

  const int tid = threadIdx.x;
  const int warp = tid >> 6;
  const int lane = tid & 63;
  const int q4 = lane >> 4;         /* the MMA row group of the lane          */
  const int cq = lane & 15;         /* the MMA column of the lane             */
  const int bid = blockIdx.x;
  const int kvh = blockIdx.y;
  const int sp = (num_splits > 1) ? (int)blockIdx.z : 0;

  /* the same shared layout as the decode kernel: one K tile and one V tile
   * per warp, no padding between the tiles */
  extern __shared__ uint16_t smem[];
  uint16_t *sK = smem;
  uint16_t *sV = sK + NWARP * KT * STRIDE;
  uint16_t *cK = sK + warp * KT * STRIDE;
  uint16_t *cV = sV + warp * KT * STRIDE;

  const int seq_len = (seqlens != nullptr) ? seqlens[bid] : S;
  const uint16_t *kbase = K + (size_t)kvh * D;
  const uint16_t *vbase = V + (size_t)kvh * D;
  const int ntiles = (seq_len + KT - 1) / KT;
  const int tiles_per_split = (ntiles + num_splits - 1) / num_splits;
  const int tile_lo = sp * tiles_per_split;
  const int tile_hi = (tile_lo + tiles_per_split < ntiles)
                          ? (tile_lo + tiles_per_split)
                          : ntiles;
  const int ngroups = (tile_hi - tile_lo + NWARP - 1) / NWARP;
  const int ps_shift = __ffs(page_size) - 1;
  const int bt_base = bid * bt_stride;

  /* page ids of the tile that is loaded now and of the tile that comes next */
  int pb0_cur = 0, pb1_cur = 0, rem_cur = 0;
  int pb0_nxt = 0, pb1_nxt = 0, rem_nxt = 0;
  auto load_page = [&](int t, int &b0, int &b1, int &rem) {
    const int k0 = t * KT;
    int pg = k0 >> ps_shift;
    /* the page ids of a tile beyond the sequence are never used to address
     * anything, but the lookup itself must stay inside the block table */
    if (pg >= bt_stride) pg = bt_stride - 1;
    rem = k0 - pg * page_size;
    b0 = block_table[bt_base + pg];
    b1 = (pg + 1 < bt_stride) ? block_table[bt_base + pg + 1] : b0;
  };

  V4U kreg[NLD], vreg[NLD];
  uint32_t acc = 0u;
  uint32_t salt = 0u;

  /* the arithmetic state of the decode kernel: the Q fragments stay in
   * registers for the whole sequence, the K and V fragments are read per tile
   * and the two accumulators live across the whole loop.  This is the state
   * that decides how many registers the kernel needs. */
  V2 qfrag[DT];
  V2 xfrag[DT], yfrag[DT];
  float acc_o[DT][4];
  float qk[DT][4];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    qfrag[dt] = {0x3C003C00u, 0x3C003C00u};
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_o[dt][j] = 0.f;
  }

  /* stage a tile into the staging registers */
  auto stage = [&](int b0, int b1, int rem) {
#pragma unroll
    for (int j = 0; j < NLD; ++j) {
      const int i = lane + j * 64;
      const int row = i / VPT;
      const int col = (i - row * VPT) * VPR;
      int slot = rem + row;
      int blk = b0;
      if (slot >= page_size) {
        slot -= page_size;
        blk = b1;
      }
      const size_t off =
          ((size_t)blk * page_size + slot) * Hkv * D + (size_t)col;
      kreg[j] = *(const V4U *)(kbase + off);
      vreg[j] = *(const V4U *)(vbase + off);
    }
  };

  /* the decode kernel's staging, verbatim: every element is guarded by
   * `key < seq_len`, the staging registers are written with an init value
   * first, and the page id is resolved per element from the block table.
   * This is the one remaining difference between the probe's pipeline and the
   * kernel's, so it has to be measured on its own. */
  const V4U init = {0u, 0u, 0u, 0u};
  auto stage_kernel = [&](int k0) {
#pragma unroll
    for (int j = 0; j < NLD; ++j) {
      const int i = lane + j * 64;
      const int row = i / VPT;
      const int col = (i - row * VPT) * VPR;
      const int key = k0 + row;
      kreg[j] = init;
      vreg[j] = init;
      if (key < seq_len) {
        const int pg = (k0 + row) >> ps_shift;
        const int blk = block_table[bt_base + pg];
        const int slot = (k0 + row) - pg * page_size;
        const size_t off =
            ((size_t)blk * page_size + slot) * Hkv * D + (size_t)col;
        kreg[j] = *(const V4U *)(kbase + off);
        vreg[j] = *(const V4U *)(vbase + off);
      }
    }
  };

  /* publish the staging registers into the shared tile */
  auto publish = [&]() {
#pragma unroll
    for (int j = 0; j < NLD; ++j) {
      const int i = lane + j * 64;
      const int row = i / VPT;
      const int col = (i - row * VPT) * VPR;
      *(V4U *)(cK + row * STRIDE + col) = kreg[j];
      *(V4U *)(cV + row * STRIDE + col) = vreg[j];
    }
  };

  /* the kernel's real fragment reads: eight 8-byte K fragments and thirty-two
   * 2-byte V fragments per thread and key tile */
  auto read_fragments = [&]() {
    uint64_t w = 0u;
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
      const uint64_t xw =
          *(const uint64_t *)(cK + cq * STRIDE + dt * 16 + 4 * q4);
      if constexpr (MODE >= MODE_PIPE_MMA) {
        xfrag[dt] = {(uint32_t)xw, (uint32_t)(xw >> 32)};
      }
      w ^= xw;
    }
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
      uint16_t yv[4];
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        yv[v] = cV[(4 * q4 + v) * STRIDE + dt * 16 + cq];
      }
      if constexpr (MODE >= MODE_PIPE_MMA) {
        yfrag[dt] = {(uint32_t)yv[0] | ((uint32_t)yv[1] << 16),
                     (uint32_t)yv[2] | ((uint32_t)yv[3] << 16)};
      }
      w ^= (uint64_t)yv[0] ^ (uint64_t)yv[1] ^ (uint64_t)yv[2] ^
           (uint64_t)yv[3];
    }
    acc ^= (uint32_t)w ^ (uint32_t)(w >> 32);
  };

  /* the kernel's arithmetic: eight QK products, eight PV products and the two
   * accumulators that live across the whole sequence.  The softmax is not
   * reproduced - it measured below 0.1 % of the kernel time - but the
   * register pressure of the real kernel is.
   *
   * `salt` makes the Q operand depend on the tile, so the eight QK products
   * cannot be hoisted out of the tile loop.  With salt == 0 the compiler is
   * free to hoist them, which is why the plain MMA mode measures the PV side
   * only. */
  auto mma_work = [&](uint32_t salt) {
    V2 qf[DT];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
      qf[dt] = qfrag[dt];
      qf[dt].x ^= salt;
    }
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
      auto r = __builtin_mxc_mma_16x16x16f16(xfrag[dt], qf[dt],
                                              {0.f, 0.f, 0.f, 0.f});
#pragma unroll
      for (int j = 0; j < 4; ++j) qk[dt][j] = (float)r[j];
    }
    float acc_s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_s[j] = qk[0][j];
#pragma unroll
    for (int dt = 1; dt < DT; ++dt)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc_s[j] += qk[dt][j];
    /* the softmax: the reference maximum is shared by the four threads that
     * own the four keys of the tile, so the kernel does two shuffles */
    float m_tile = acc_s[0];
#pragma unroll
    for (int j = 1; j < 4; ++j) m_tile = fmaxf(m_tile, acc_s[j]);
    m_tile = fmaxf(m_tile, __shfl_xor_sync(FULL_MASK64, m_tile, 16));
    m_tile = fmaxf(m_tile, __shfl_xor_sync(FULL_MASK64, m_tile, 32));
    const float corr = m_tile * 1.0e-6f;
#pragma unroll
    for (int dt = 0; dt < DT; ++dt)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc_o[dt][j] *= corr;
    V2 pfrag = {(uint32_t)acc_s[0], (uint32_t)acc_s[1]};
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
      auto r = __builtin_mxc_mma_16x16x16f16(
          yfrag[dt], pfrag,
          {acc_o[dt][0], acc_o[dt][1], acc_o[dt][2], acc_o[dt][3]});
#pragma unroll
      for (int j = 0; j < 4; ++j) acc_o[dt][j] = (float)r[j];
    }
  };

  /* a plain read-back of the staged tile, used by the non-fragment modes */
  auto read_back = [&]() {
    uint32_t w = 0u;
#pragma unroll
    for (int j = 0; j < NLD; ++j) {
      const int i = lane + j * 64;
      const int row = i / VPT;
      const int col = (i - row * VPT) * VPR;
      const volatile uint32_t *p =
          reinterpret_cast<const volatile uint32_t *>(cK + row * STRIDE + col);
      w ^= p[0] ^ p[1] ^ p[2] ^ p[3];
    }
    acc ^= w;
  };

  /* consume the staging registers so that no load can be removed */
  auto consume_regs = [&]() {
#pragma unroll
    for (int j = 0; j < NLD; ++j) {
      acc ^= kreg[j].x ^ kreg[j].y ^ kreg[j].z ^ kreg[j].w;
      acc ^= vreg[j].x ^ vreg[j].y ^ vreg[j].z ^ vreg[j].w;
    }
  };

  if constexpr (MODE == MODE_PIPE || MODE == MODE_PIPE_FRAG) {
    /* the kernel's pipeline: the first tile is staged and published before the
     * loop, and from then on the loads of the next tile are issued before the
     * current tile is read */
    const int tb0 = tile_lo + warp;
    load_page(tb0, pb0_cur, pb1_cur, rem_cur);
    stage(pb0_cur, pb1_cur, rem_cur);
    publish();
    __syncwarp();
    /* the page ids of the tile that is prefetched first, and of the one after
     * it - the same rotation the decode kernel performs */
    load_page(tb0 + NWARP, pb0_cur, pb1_cur, rem_cur);
    load_page(tb0 + 2 * NWARP, pb0_nxt, pb1_nxt, rem_nxt);

    for (int it = 0; it < ngroups; ++it) {
      const int tb = tile_lo + it * NWARP + warp;
      const int tb_next = tb + NWARP;
      const bool has_next = (tb_next < tile_hi);
      if (has_next) {
        if constexpr (MODE == MODE_PIPE_KERNEL_STAGING) {
          stage_kernel(tb_next * KT);
        } else {
          stage(pb0_cur, pb1_cur, rem_cur);
        }
        asm volatile("" ::: "memory");
      }
      if (has_next && (tb_next + NWARP) < tile_hi) {
        load_page(tb_next + NWARP, pb0_nxt, pb1_nxt, rem_nxt);
      }
      __syncwarp();
      if (tb < tile_hi) {
        if constexpr (MODE == MODE_PIPE_FULL) {
          read_fragments();
          salt += 1u;
          mma_work(salt);
        } else if constexpr (MODE == MODE_PIPE_MMA) {
          read_fragments();
          mma_work(0u);
        } else if constexpr (MODE == MODE_PIPE_FRAG) {
          read_fragments();
        } else {
          read_back();
        }
      }
      if (has_next) {
        /* the shared tile has to be read out before the next tile overwrites
         * it - the same barrier order as the decode kernel */
        __syncwarp();
        publish();
        __syncwarp();
      }
      pb0_cur = pb0_nxt;
      pb1_cur = pb1_nxt;
      rem_cur = rem_nxt;
    }
  } else {
    for (int it = 0; it < ngroups; ++it) {
      const int tb = tile_lo + it * NWARP + warp;
      if (tb < tile_hi) {
        load_page(tb, pb0_cur, pb1_cur, rem_cur);
        stage(pb0_cur, pb1_cur, rem_cur);
        if constexpr (MODE >= MODE_STORE) {
          publish();
          __syncwarp();
        }
        if constexpr (MODE == MODE_STORE_RB) {
          read_back();
        }
        consume_regs();
      }
    }
  }

  if constexpr (MODE >= MODE_PIPE_MMA) {
#pragma unroll
    for (int dt = 0; dt < DT; ++dt)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t bits;
        memcpy(&bits, &acc_o[dt][j], 4);
        acc ^= bits;
      }
  }

  sink[(((size_t)blockIdx.z * gridDim.y + kvh) * gridDim.x + bid) *
           (64 * NWARP) +
       (size_t)tid] = acc;
}

extern "C" void probe_stage_run(const void *K, const void *V,
                                const void *block_table, const void *seqlens,
                                void *sink, int B, int S, int Hkv,
                                int page_size, int bt_stride, int num_splits,
                                int mode, int nwarp, int smem_bytes,
                                void *stream) {
  dim3 grid(B, Hkv, num_splits);
  /* the shared memory the kernel reserves for the same warp count */
  const int kernel_smem = nwarp * 2 * 16 * (128 + 16) * 2;
  const size_t smem = (size_t)(smem_bytes > 0 ? smem_bytes : kernel_smem);
#define LAUNCH(M, W)                                                            \
  probe_stage_kernel<M, W>                                                      \
      <<<grid, 64 * W, smem, (mcStream_t)stream>>>(                            \
          (const uint16_t *)K, (const uint16_t *)V, (const int *)block_table,   \
          (const int *)seqlens, (uint32_t *)sink, S, Hkv, page_size, bt_stride, \
          num_splits);
#define BY_MODE(W)                                                              \
  switch (mode) {                                                               \
    case 0: LAUNCH(0, W) break;                                                 \
    case 1: LAUNCH(1, W) break;                                                 \
    case 2: LAUNCH(2, W) break;                                                 \
    case 3: LAUNCH(3, W) break;                                                 \
    case 4: LAUNCH(4, W) break;                                                 \
    case 5: LAUNCH(5, W) break;                                                 \
    case 6: LAUNCH(6, W) break;                                                 \
    case 7: LAUNCH(7, W) break;                                                 \
    default: break;                                                             \
  }
  switch (nwarp) {
    case 1: BY_MODE(1) break;
    case 2: BY_MODE(2) break;
    case 3: BY_MODE(3) break;
    case 4: BY_MODE(4) break;
    case 6: BY_MODE(6) break;
    default: break;
  }
#undef BY_MODE
#undef LAUNCH
}
