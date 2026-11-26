/**
 * mma_decode_kernel_v3.cpp — cp.async (bsm128) staging experiment.
 *
 * ============================ REJECTED — KEEP AS NEGATIVE EVIDENCE =============
 * This variant is NOT a candidate.  On C500 (2026-11-27) it produced non-finite
 * output in 93/192 measured quality checks and it was 0.49-0.69x the time of the
 * v2b kernel on the memory-bound shapes.  Two independent reasons:
 *   * the `__builtin_mxc_ldg_b128_bsm_predicator` path still returns NaN/Inf, so
 *     the numerical contract is broken;
 *   * the multi-stage shared-memory pipeline doubles the staging footprint,
 *     which on C500's 64 KiB per-AP budget drops the CTA count per AP from 2 to
 *     1 and costs ~31% on its own.
 * The file is kept so the negative result stays reproducible and auditable.
 * Do not build it as a release candidate.
 * =============================================================================
 *
 * mma_decode_kernel.cpp — tensor-core (MACA 16x16x16) decode prototype.
 *
 * Contract (measured on C500 with mma1_probe):
 *   builtin_mma(X, Y, C) -> D[m = 4*(tid>>4) + j][n = tid&15] += X[k][m] * Y[k][n]
 *   where X and Y are row-major 16x16 matrices and thread tid loads
 *   X[4*(tid>>4)+v][tid&15] (v = 0..3) into reg0={v0,v1}, reg1={v2,v3}.
 *
 * Algorithm (one CTA per (batch, kv_head), NWARP warps of 64 threads):
 *   QK: D[key][query] = sum_d K[key][d] * Q[query][d]
 *        -> X[d][key] = K[key][d] (X = K^T), Y[d][query] = Q[query][d] (Y = Q^T)
 *   PV: D[dim][query] = sum_key V[key][dim] * P[query][key]
 *        -> X[key][dim] = V[key][dim] (X = V), Y[key][query] = P[query][key] (Y = P^T)
 *
 * Properties that make this cheap on GQA:
 *   * the accumulator holds 4 consecutive KEYS of one query head, so the
 *     softmax reduction over keys is thread-local;
 *   * the exponent reference (the running maximum) is shared by the four
 *     threads that own those keys, because the PV MMA sums the 16 keys inside
 *     the tensor core -- a per-thread maximum would scale different keys by
 *     different factors;
 *   * the next key tile's global loads are issued before the current tile's
 *     math, so the HBM latency is hidden.
 *
 * NWARP: the warps of one CTA take different key tiles.  With one warp per
 * CTA nothing hides the fragment load latency behind other work -- the
 * measured cost of one MMA went from 22-30 cycles in isolation to about
 * 100 cycles in situ -- and the staging stage is limited by how many bytes
 * are in flight.  More warps per CTA fix both, and the warps are fully
 * independent (each owns its own K/V tiles), so the tile loop needs no
 * barrier at all.
 *
 * The GQA cost: a 16x16 MMA tile can only carry the query heads of one KV
 * head, so only GQ/16 of the tile is useful.
 */
#include <mc_runtime.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#ifndef MXFA_NATIVE_HALF_CONVERT
#define MXFA_NATIVE_HALF_CONVERT 0
#endif

#if MXFA_NATIVE_HALF_CONVERT
#include <common/maca_fp16.h>
#endif

using V2 = __NATIVE_VECTOR__(2, uint32_t);
typedef __NATIVE_VECTOR__(4, int) V4;
typedef __NATIVE_VECTOR__(2, unsigned int) V2U;

/* v3: cp.async style 128-bit global -> shared copy.
 *
 * The frozen v1 kernel and the v2 kernel both stage the KV tiles through
 * registers: a global load into a register, then a shared-memory store.  For a
 * D=128 tile that is eight 8-byte loads plus eight shared stores for K and the
 * same for V, so thirty-two memory instructions per thread per tile, and the
 * shared stores cannot start before the loads land.
 *
 * MACA exposes the same primitive the vendor kernel uses
 * (__builtin_mxc_ldg_b128_bsm_predicator, see
 * mcflashinfer/cp_async.cuh): one instruction copies sixteen bytes straight
 * from global memory into shared memory, asynchronously.  The same tile then
 * costs four instructions per tensor, and the wait is a single counted
 * arrival instead of a chain of dependent load/store pairs.
 *
 * The in-house data-path probe measured this difference on the same device:
 * the counted asynchronous path reached 1052-1090 GB/s while the pure global
 * path reached 256-257 GB/s.
 */
#ifndef MXFA_V3_CPASYNC
#define MXFA_V3_CPASYNC 1
#endif
#ifndef MXFA_V3_STAGES
#define MXFA_V3_STAGES 2
#endif
/* page values prefetched per key tile */
#ifndef MXFA_V2_MAXPAGES
#define MXFA_V2_MAXPAGES 4
#endif
/* smallest power of two that is >= n (n <= 16) */
#define MXFA_V3_NEXT_POW2(n)                                             \
  (((n) <= 1) ? 1                                                       \
   : ((n) <= 2) ? 2                                                     \
   : ((n) <= 4) ? 4                                                     \
   : ((n) <= 8) ? 8                                                     \
                : 16)

#if MXFA_V3_CPASYNC
/* 128-bit copy: eight halves per instruction. */
#define MXFA_V3_LDHALVES 8
static __device__ __forceinline__ void bsm128(void *smem_dst,
                                              const void *gmem_src, bool pred) {
  __builtin_mxc_ldg_b128_bsm_predicator((V4 *)smem_dst, (V4 *)gmem_src, 0, true,
                                        true, false, true, pred, 1, MACA_ICMP_EQ);
}
#endif

/* v2: 16-byte staging load.
 *
 * The frozen kernel staged the KV tiles with 8-byte loads (four halves per
 * thread), so a D=128 key row of 256 bytes needed 32 threads and eight load
 * instructions per thread per tile.  With 16-byte loads the same row needs
 * 16 threads and four instructions, which halves the memory instruction
 * count and lets each request cover a full 128-byte sector pair.
 */
#ifndef MXFA_V2_LOAD16
#define MXFA_V2_LOAD16 0
#endif

#if MXFA_V2_LOAD16
typedef __NATIVE_VECTOR__(4, unsigned int) V4U;
#define MXFA_V2_LDTYPE V4U
#define MXFA_V2_LDINIT {0u, 0u, 0u, 0u}
#define MXFA_V2_LDBYTES 16
#define MXFA_V2_LDHALVES 8
#else
#define MXFA_V2_LDTYPE V2U
#define MXFA_V2_LDINIT {0u, 0u}
#define MXFA_V2_LDBYTES 8
#define MXFA_V2_LDHALVES 4
#endif

__device__ __forceinline__ uint32_t pk2(uint16_t lo, uint16_t hi) {
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float fast_h2f(unsigned short h) {
  unsigned int bits = ((unsigned int)(h & 0x8000u)) << 16;
  unsigned int expv = (h >> 10) & 0x1Fu;
  bits |= ((expv + 112u) << 23) | ((unsigned int)(h & 0x3FFu) << 13);
  float f; memcpy(&f, &bits, 4); return expv ? f : 0.f;
}
__device__ __forceinline__ unsigned short fast_f2h(float f) {
#if MXFA_NATIVE_HALF_CONVERT
  __half_raw raw = __float2half_rn(f);
  return raw.x;
#else
  unsigned int x; memcpy(&x, &f, 4);
  unsigned int sign = (x >> 16) & 0x8000u;
  int e = (int)((x >> 23) & 0xFFu) - 127 + 15;
  unsigned int man = x & 0x7FFFFFu;
  if (((x >> 23) & 0xFFu) == 0xFF)
    return (unsigned short)(sign | 0x7C00u | (man ? 0x200u : 0u));
  if (e >= 31) return (unsigned short)(sign | 0x7C00u);
  if (e <= 0) {
    if (e < -10) return (unsigned short)sign;
    man |= 0x800000u;
    int sh = 14 - e;
    unsigned int m = man >> sh;
    unsigned int rem = man & ((1u << sh) - 1u);
    unsigned int half = 1u << (sh - 1);
    if (rem > half || (rem == half && (man & 1u))) m++;
    return (unsigned short)(sign | m);
  }
  unsigned int m = man >> 13;
  unsigned int rem = man & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (man & 1u))) m++;
  if (m == 0x400u) { m = 0; e++; if (e >= 31) return (unsigned short)(sign | 0x7C00u); }
  return (unsigned short)(sign | ((unsigned int)e << 10) | m);
#endif
}

#define FULL_MASK64 ((unsigned long long)-1)

#ifndef MXFA_SINGLE_BUFFER
#define MXFA_SINGLE_BUFFER 0
#endif

#ifndef MXFA_V_TRANSPOSE
#define MXFA_V_TRANSPOSE 0
#endif

#ifndef MXFA_STRIP_COMPUTE
#define MXFA_STRIP_COMPUTE 0
#endif

#ifndef MXFA_Q_IN_K_BUFFER
#define MXFA_Q_IN_K_BUFFER 0
#endif

#ifndef MXFA_STRIDE_PAD
#define MXFA_STRIDE_PAD 16
#endif

#if MXFA_Q_IN_K_BUFFER && defined(MXFA_QFRAG_SMEM)
#error "MXFA_Q_IN_K_BUFFER requires register-resident Q fragments"
#endif

/* Element offset of one (key, dim) pair inside a K or V cache.
 * The paged layout is [page, slot, kv_heads, head_dim] addressed through
 * a per-sequence block table, which is what vLLM hands to the backend;
 * the dense layout is [batch, seq, kv_heads, head_dim].
 *
 * v2: the block-table lookup is separated from the data offset.  The frozen
 * v1 kernel resolved the page inside this helper, so every staged element
 * carried a dependent global load: the page index had to come back from
 * memory before the K/V address was even known, and the K/V load could not
 * issue until then.  Here the page values are fetched once per key tile and
 * passed in, so the K/V loads no longer wait on a second memory round trip.
 */
static __device__ __forceinline__ size_t kv_offset_from_block(
    int blk, int page_size, int key, int Hkv, int D, int col) {
  const int slot = key - (key / page_size) * page_size;
  return ((size_t)blk * page_size + slot) * Hkv * D + (size_t)col;
}

static __device__ __forceinline__ size_t kv_offset(
    const int *__restrict__ block_table, int bt_stride, bool paged,
    int page_size, int bid, int key, int Hkv, int D, int col) {
  if (paged) {
    int blk = block_table[(size_t)bid * bt_stride + key / page_size];
    return kv_offset_from_block(blk, page_size, key, Hkv, D, col);
  }
  return (size_t)key * Hkv * D + (size_t)col;
}

template <bool TRANSPOSE>
static __device__ __forceinline__ void store_v_fragment(
    uint16_t *base, int row, int col, int stride, V2U value) {
  if constexpr (TRANSPOSE) {
    uint16_t halves[4];
    memcpy(halves, &value, sizeof(halves));
#pragma unroll
    for (int v = 0; v < 4; ++v)
      base[(size_t)(col + v) * stride + row] = halves[v];
  } else {
    *(V2U *)(base + (size_t)row * stride + col) = value;
  }
}

#if MXFA_V2_LOAD16
/* v2 variant: stores a 16-byte staging value. */
template <bool TRANSPOSE>
static __device__ __forceinline__ void store_v_fragment16(
    uint16_t *base, int row, int col, int stride, V4U value) {
  if constexpr (TRANSPOSE) {
    uint16_t halves[8];
    memcpy(halves, &value, sizeof(halves));
#pragma unroll
    for (int v = 0; v < 8; ++v)
      base[(size_t)(col + v) * stride + row] = halves[v];
  } else {
    *(V4U *)(base + (size_t)row * stride + col) = value;
  }
}
#endif

template <int D, int GQ, int STAGE, int NWARP>
__global__ __launch_bounds__(64 * NWARP) void mma_decode_kernel(
    const uint16_t *__restrict__ Q, const uint16_t *__restrict__ K,
    const uint16_t *__restrict__ V, uint16_t *__restrict__ O,
    const int *__restrict__ block_table, const int *__restrict__ seqlens,
    float *__restrict__ o_scratch, float *__restrict__ lse_scratch,
    int S, int Hq, int Hkv, int page_size, int bt_stride,
    int split_id, int num_splits, float scale) {
  constexpr int KT = 16;             /* key tile                                 */
  constexpr int DT = D / 16;         /* dim tiles                                */
  constexpr int STRIDE = D + MXFA_STRIDE_PAD;
  constexpr int V_STRIDE = MXFA_V_TRANSPOSE ? (KT + 16) : STRIDE;
  constexpr int V_ROWS = MXFA_V_TRANSPOSE ? D : KT;
#if MXFA_V3_CPASYNC
  /* v3: the shared-memory pipeline depth, in key tiles. */
  constexpr int NS = MXFA_V3_STAGES;
  constexpr int BUFFER_COUNT = NS;
#else
  constexpr int BUFFER_COUNT = MXFA_SINGLE_BUFFER ? 1 : 2;
#endif
#if MXFA_V3_CPASYNC
  /* v3 stages through cp.async, so the chunk width is fixed at 128 bit. */
  constexpr int VPR = MXFA_V3_LDHALVES;    /* halves per staging copy             */
  constexpr int VPT = D / VPR;             /* copy chunks per key row              */
  constexpr int NLD = KT * VPT / 64;       /* copies per thread per tile           */
#else
  constexpr int VPR = MXFA_V2_LDHALVES;    /* halves per staging load             */
  constexpr int VPT = D / VPR;             /* load chunks per key row            */
  constexpr int NLD = KT * VPT / 64;       /* loads per thread per tile           */
#endif
  static_assert(STRIDE >= D, "shared-memory stride cannot truncate a row");
#if MXFA_V3_CPASYNC
  static_assert(NS >= 1, "the v3 pipeline needs at least one stage");
  static_assert((NS & (NS - 1)) == 0,
                "the v3 pipeline depth must be a power of two");
  static_assert(
      MXFA_V_TRANSPOSE == 0,
      "cp.async staging cannot transpose V in shared memory");
  /* copies per thread per tile per tensor, and the steady-state wait */
  constexpr int V3_CPL = NLD;
  constexpr int V3_WAIT = V3_CPL * (2 * NS - 1);
  /*
   * The page-value ring.
   *
   * The ring holds the physical page ids of the tiles this warp will issue,
   * one slot per tile.  It lives in shared memory: a runtime-indexed access
   * into a local array makes the MACA LLVM backend emit a malformed shift and
   * fail the whole compilation, while shared memory is the pattern the vendor
   * kernel (kv_offset_smem) and M1 (bt_smem) already use on this device.
   *
   * The ring must be at least 2*NS slots so that the slot of the tile being
   * issued is never the slot of the tile being fetched.
   */
  constexpr int V3_RING = MXFA_V3_NEXT_POW2(NS + 2);
  constexpr int V3_SLOTS = MXFA_V2_MAXPAGES + 1; /* page ids plus the count */
  constexpr int V3_INTS = NWARP * V3_RING * V3_SLOTS;
  constexpr int V3_PAD = (4 - (V3_INTS % 4)) % 4; /* keep the tiles aligned */
  constexpr int V3_BYTES = (V3_INTS + V3_PAD) * 4;
  static_assert(V3_RING >= 2 * NS, "the page ring must not alias a live tile");
  static_assert((V3_RING & (V3_RING - 1)) == 0,
                "the page ring size must be a power of two");
#endif
  static_assert(
      STRIDE % VPR == 0,
      "shared-memory rows must preserve the staging vector alignment");
#if MXFA_V3_CPASYNC
  static_assert(D % 8 == 0, "cp.async staging needs a head_dim multiple of 8");
  static_assert(
      (STRIDE * 2) % 16 == 0,
      "cp.async staging needs 16-byte aligned shared-memory rows");
#endif
#ifndef MXFA_QK_TILES
#define MXFA_QK_TILES DT
#endif
#ifndef MXFA_PV_TILES
#define MXFA_PV_TILES DT
#endif

  const int tid = threadIdx.x;        /* 0..64*NWARP-1                           */
  const int warp = tid >> 6;          /* 0..NWARP-1                              */
  const int lane = tid & 63;          /* lane inside the 64-thread MMA group    */
  const int q4 = lane >> 4;           /* 0..3   -> the 4 MMA rows the thread owns */
  const int cq = lane & 15;           /* 0..15  -> the query slot inside the tile */
  const int bid = blockIdx.x;
  const int kvh = blockIdx.y;
  const int qbase = kvh * GQ;

  extern __shared__ uint16_t smem[];
#if MXFA_V3_CPASYNC
  int *sBT = reinterpret_cast<int *>(smem);             /* [NWARP][V3_RING][V3_SLOTS] */
  uint16_t *sK = reinterpret_cast<uint16_t *>(smem) + (V3_BYTES / 2);
#else
  uint16_t *sK = smem;                                  /* [BUFFER_COUNT*NWARP][KT][STRIDE] */
#endif
  uint16_t *sV = sK + BUFFER_COUNT * NWARP * KT * STRIDE;
  uint16_t *sQ = MXFA_Q_IN_K_BUFFER
      ? sK
      : sV + BUFFER_COUNT * NWARP * V_ROWS * V_STRIDE;

  /* ---- load Q (once, shared by every warp) ---- */
  if constexpr (STAGE >= 1) {
    const uint16_t *qsrc = Q + (size_t)bid * Hq * D + (size_t)qbase * D;
    for (int i = tid; i < 16 * D; i += 64 * NWARP) {
      int row = i / D, col = i - row * D;
      /* rows >= GQ belong to query slots that do not exist: zero them so the
       * MMA never reads uninitialised shared memory. */
      sQ[row * STRIDE + col] = (row < GQ) ? qsrc[(size_t)row * D + col] : (uint16_t)0;
    }
  }
  __syncthreads();

  const bool paged = block_table != nullptr;
  const int seq_len = (seqlens != nullptr) ? seqlens[bid] : S;
  const uint16_t *kbase = paged
      ? (K + (size_t)kvh * D)
      : (K + ((size_t)bid * S) * Hkv * D + (size_t)kvh * D);
  const uint16_t *vbase = paged
      ? (V + (size_t)kvh * D)
      : (V + ((size_t)bid * S) * Hkv * D + (size_t)kvh * D);
  const int ntiles = (seq_len + KT - 1) / KT;
  /* KV split: this CTA covers a contiguous slice of the key range, so
   * that several CTAs can work on one sequence in parallel.  The
   * per-sequence length keeps the slices independent. */
  /* the split index comes from the grid so that all splits of a sequence
   * run concurrently */
  const int sp = (num_splits > 1) ? (int)blockIdx.z : split_id;
  const int tiles_per_split = (ntiles + num_splits - 1) / num_splits;
  const int tile_lo = sp * tiles_per_split;
  const int tile_hi = (tile_lo + tiles_per_split < ntiles)
                       ? (tile_lo + tiles_per_split) : ntiles;
  const int ngroups = (tile_hi - tile_lo + NWARP - 1) / NWARP;

  /* ---- Q fragments stay in registers for the whole sequence ---- */
  V2 qfrag[DT];
#ifndef MXFA_QFRAG_SMEM
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    uint16_t yv[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) yv[v] = sQ[cq * STRIDE + dt * 16 + 4 * q4 + v];
    qfrag[dt] = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])};
  }
#endif
#if MXFA_Q_IN_K_BUFFER
  /*
   * Every warp reads the shared Q tile before any warp may reuse the same
   * storage for its first K tile. This is a one-time block barrier, not a
   * claim that shared memory is released dynamically.
   */
  __syncthreads();
#endif

  float acc_o[DT][4];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_o[dt][j] = 0.f;
  float m_prev = -3.0e38f;
  float l_prev = 0.f;
  float p[4] = {0.f, 0.f, 0.f, 0.f};

  /* ---- per warp prefetch registers ---- */
  MXFA_V2_LDTYPE kreg[NLD], vreg[NLD];
#if MXFA_STRIP_COMPUTE
  uint32_t strip_checksum =
      0x9e3779b9u ^ (uint32_t)tid ^ ((uint32_t)bid << 8)
      ^ ((uint32_t)kvh << 16) ^ ((uint32_t)sp << 24);
#endif

  /*
   * v2: page-table prefetch.
   *
   * The paged KV layout addresses a key through the per-sequence block table,
   * so the address of a KV element depends on a value that lives in memory.
   * The frozen kernel resolved that value inside the staging loop, so each
   * staged element waited for a full memory round trip before its K/V load
   * could even be addressed.
   *
   * Here the page values of a key tile are fetched once, ahead of the tile
   * that needs them, and the staging loop then derives every offset from
   * registers.
   *
   * A tile of KT=16 keys can straddle a page boundary, so the tile may touch
   * more than one page.  The values are therefore kept in a small array that
   * covers every page the tile spans; when the span is wider than the array
   * (only reachable for a page size below the tile size) the staging path
   * falls back to the direct per-element lookup, which is slower but exact.
   */
  constexpr int V2_MAXPAGES = MXFA_V2_MAXPAGES;
  const int ps_shift = (page_size > 0 && (page_size & (page_size - 1)) == 0)
                           ? (__ffs(page_size) - 1)
                           : -1;
  const int bt_base = (int)((size_t)bid * bt_stride);

  /*
   * Fetch the page values of one key tile.  All threads of the warp ask for
   * the same pages, so the loads are broadcasts; the point is that they happen
   * once per tile instead of once per staged element.  The addresses are
   * independent of each other, so the loads pipeline.
   */
  auto fetch_pages = [&](int tile, int *out, int &count) {
    count = 0;
    if (!paged || tile < 0) return;
    const int k0 = tile * KT;
    const int p_lo = (ps_shift >= 0) ? (k0 >> ps_shift) : (k0 / page_size);
    const int rem = k0 - p_lo * page_size;
    const int span = (ps_shift >= 0) ? ((rem + KT - 1) >> ps_shift)
                                     : ((rem + KT - 1) / page_size);
    const int np = span + 1;
    if (np > V2_MAXPAGES) {
      count = -1; /* too many pages: use the direct lookup */
      return;
    }
#pragma unroll
    for (int i = 0; i < V2_MAXPAGES; ++i) {
      if (i < np) out[i] = block_table[bt_base + p_lo + i];
    }
    count = np;
  };

#if MXFA_V3_CPASYNC
  /*
   * v3: a ring of page values.
   *
   * The tile a warp owns is tile_lo + it*NWARP + warp, so the tile issued NS
   * iterations ahead is tile_lo + (it+NS)*NWARP + warp.  Its page values have
   * to be in registers before the copies are issued, and they come from a
   * global load, so they are fetched one iteration earlier and the latency
   * is covered by the current tile's arithmetic.
   *
   * The ring size is a power of two: a modulo by a non-power-of-two constant
   * is expanded into a magic-number multiply, and the MACA LLVM backend
   * mis-typed the shift in that sequence (i64 value shifted by an i32 amount),
   * which broke the whole compilation.
   */
  /*
   * Fetch the page values of one tile into the shared ring.
   *
   * The count is stored next to the page ids: -1 marks a tile that spans more
   * pages than the ring can hold, which only happens for a page size below
   * the tile size; the staging path then falls back to the direct lookup.
   */
  auto v3_fetch = [&](int tile, int slot) {
    int *out = sBT + (warp * V3_RING + slot) * V3_SLOTS;
    if (!paged) {
      out[V2_MAXPAGES] = 0;
      return;
    }
    const int k0 = tile * KT;
    if (k0 >= seq_len) {
      /* The tile is past the end of the sequence: its page index would run
       * past the end of the block table. */
      out[V2_MAXPAGES] = 0;
      return;
    }
    const int p_lo = (ps_shift >= 0) ? (k0 >> ps_shift) : (k0 / page_size);
    const int rem = k0 - p_lo * page_size;
    const int span = (ps_shift >= 0) ? ((rem + KT - 1) >> ps_shift)
                                     : ((rem + KT - 1) / page_size);
    const int np = span + 1;
    if (np > V2_MAXPAGES) {
      out[V2_MAXPAGES] = -1;
      return;
    }
#pragma unroll
    for (int i = 0; i < V2_MAXPAGES; ++i)
      out[i] = (i < np) ? block_table[bt_base + p_lo + i] : 0;
    out[V2_MAXPAGES] = np;
  };

#pragma unroll
  for (int s = 0; s < V3_RING; ++s) {
    v3_fetch(tile_lo + s * NWARP + warp, s);
  }

  /* Issue the cp.async copies of one tile into one shared-memory stage. */
  auto v3_issue = [&](int t, int stage, bool want_k) {
    const int tb = tile_lo + t * NWARP + warp;
    if (tb >= tile_hi) return;
    const int k0 = tb * KT;
    const int p_lo = (ps_shift >= 0) ? (k0 >> ps_shift) : (k0 / page_size);
    const int rem = k0 - p_lo * page_size;
    const int slot = (unsigned)t & (V3_RING - 1);
    const int *pblk = sBT + (warp * V3_RING + slot) * V3_SLOTS;
    const int npg = pblk[V2_MAXPAGES];
    uint16_t *cKs = sK + (stage * NWARP + warp) * KT * STRIDE;
    uint16_t *cVs = sV + (stage * NWARP + warp) * V_ROWS * V_STRIDE;
#pragma unroll
    for (int j = 0; j < NLD; ++j) {
      const int i = lane + j * 64;
      const int row = i / VPT;
      const int col = (i - row * VPT) * VPR;
      const int key = k0 + row;
      const bool ok = (key < seq_len);
      size_t off = 0;
      if (ok) {
        if (paged && npg > 0) {
          const int pg = (ps_shift >= 0)
                             ? (p_lo + ((rem + row) >> ps_shift))
                             : (p_lo + (rem + row) / page_size);
          const int blk = pblk[pg - p_lo];
          off = kv_offset_from_block(blk, page_size, key, Hkv, D, col);
        } else {
          off = kv_offset(block_table, bt_stride, paged, page_size, bid, key,
                          Hkv, D, col);
        }
      }
      if (want_k) {
        bsm128(cKs + row * STRIDE + col, kbase + off, ok);
      } else {
        bsm128(cVs + row * V_STRIDE + col, vbase + off, ok);
      }
    }
  };

  auto v3_issue_k = [&](int it) {
    v3_issue(it + NS, (unsigned)it & (NS - 1), true);
  };
  auto v3_issue_v = [&](int it) {
    v3_issue(it + NS, (unsigned)it & (NS - 1), false);
  };

  /*
   * Prologue: stage the first NS tiles.
   *
   * The issue inside the loop only ever stages tile (it + NS), so without a
   * prologue the first NS tiles would never be copied and the first wait
   * would have nothing to wait for.  The issue order is K then V per tile,
   * which is the order the counted arrival relies on.
   */
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    v3_issue(s, s & (NS - 1), true);
    v3_issue(s, s & (NS - 1), false);
  }
#endif

  /* page values of the tile this iteration stages / the next one */
  int pblk_cur[V2_MAXPAGES], pblk_next[V2_MAXPAGES];
  int npg_cur = 0, npg_next = 0;
  /* the first tile of this warp */
  fetch_pages(tile_lo + warp, pblk_cur, npg_cur);

  for (int it = 0; it < ngroups; ++it) {
    const int tb = tile_lo + it * NWARP + warp;  /* this warp's tile          */
#if MXFA_V3_CPASYNC
    /* The unsigned mask keeps the ring index out of the signed-remainder
     * expansion, which the MACA LLVM backend mis-compiles. */
    const int cur = ((unsigned)it & (NS - 1)) * NWARP + warp;
#else
    const int cur = (MXFA_SINGLE_BUFFER ? 0 : (it & 1)) * NWARP + warp;
                                                /* current staging buffer    */
#endif
    uint16_t *cK = sK + cur * KT * STRIDE;
    uint16_t *cV = sV + cur * V_ROWS * V_STRIDE;

#if !MXFA_V3_CPASYNC
    /* v2: rotate the prefetched page values into place.  Doing this at the
     * top of the iteration keeps it correct for every exit path. */
    if (it > 0) {
#pragma unroll
      for (int i = 0; i < V2_MAXPAGES; ++i) pblk_cur[i] = pblk_next[i];
      npg_cur = npg_next;
    }
#endif

#if MXFA_V3_CPASYNC
    /*
     * v3: wait for the K copies of this tile.
     *
     * The copies were issued NS iterations ago, one stage ahead of the
     * compute, so their latency overlaps with the previous tile's arithmetic.
     * arrive_gvmcnt counts the outstanding global vector copies of this
     * thread; the copies retire in issue order, so "at most W outstanding"
     * means "the W oldest have landed".
     */
    __builtin_mxc_arrive_gvmcnt(V3_WAIT);
    __builtin_mxc_barrier_inst();
    __syncwarp();
    /* Fetch the page values of the tile that will be issued next iteration.
     * The load overlaps with the current tile's arithmetic. */
    /* The fetch prepares the tile that the issue one iteration later
     * consumes, so it has to write that tile's slot. */
    v3_fetch(tile_lo + (it + NS + 1) * NWARP + warp,
             (unsigned)(it + NS + 1) & (V3_RING - 1));
#else
    if constexpr (STAGE >= 2) {
      if (tb < tile_hi) {
        const int k0 = tb * KT;
        /* v2: the page values of this tile are already in registers. */
        const int p_lo = (ps_shift >= 0) ? (k0 >> ps_shift) : (k0 / page_size);
        const int rem = k0 - p_lo * page_size;
#pragma unroll
        for (int j = 0; j < NLD; ++j) {
          int i = lane + j * 64;
          int row = i / VPT;
          int col = (i - row * VPT) * VPR;
          int key = k0 + row;
          kreg[j] = MXFA_V2_LDINIT;
          vreg[j] = MXFA_V2_LDINIT;
          if (key < seq_len) {
            size_t off;
            if (paged && npg_cur > 0) {
              const int pg = (ps_shift >= 0)
                                 ? (p_lo + ((rem + row) >> ps_shift))
                                 : (p_lo + (rem + row) / page_size);
              const int blk = pblk_cur[pg - p_lo];
              off = kv_offset_from_block(blk, page_size, key, Hkv, D, col);
            } else {
              off = kv_offset(block_table, bt_stride, paged, page_size, bid,
                              key, Hkv, D, col);
            }
#if MXFA_V2_LOAD16
            kreg[j] = *(const V4U *)(kbase + off);
            vreg[j] = *(const V4U *)(vbase + off);
#else
            kreg[j] = *(const V2U *)(kbase + off);
            vreg[j] = *(const V2U *)(vbase + off);
#endif
          }
        }
        /* publish into the shared buffer */
#pragma unroll
        for (int j = 0; j < NLD; ++j) {
          int i = lane + j * 64;
          int row = i / VPT;
          int col = (i - row * VPT) * VPR;
#if MXFA_V2_LOAD16
          *(V4U *)(cK + row * STRIDE + col) = kreg[j];
          store_v_fragment16<MXFA_V_TRANSPOSE>(
              cV, row, col, V_STRIDE, vreg[j]);
#else
          *(V2U *)(cK + row * STRIDE + col) = kreg[j];
          store_v_fragment<MXFA_V_TRANSPOSE>(
              cV, row, col, V_STRIDE, vreg[j]);
#endif
        }
      }
      /* v2: prefetch the page values of the next tile.  The load is issued
       * while the current tile's data loads are still in flight, so its
       * latency overlaps with the arithmetic instead of stalling the next
       * staging round. */
      const int tbn = tile_lo + (it + 1) * NWARP + warp;
      if (tbn < tile_hi) {
        fetch_pages(tbn, pblk_next, npg_next);
      }
      /* The other threads of this warp have to be done writing the tile
       * before the MMA reads it.  Without this barrier the fragment
       * loads race the staging and the kernel returns zeros now and
       * then, which is exactly what the split path exposed. */
#ifdef MXFA_WARP_BARRIER
      __syncwarp();
#else
      __syncthreads();
#endif
#if MXFA_STRIP_COMPUTE
      /*
       * Research-only load/staging diagnostic.  Keep the real paged K/V loads,
       * register staging, shared-memory stores, and synchronization.
       * Read the staged values back through volatile shared-memory pointers
       * so the compiler cannot remove either the global loads or the shared
       * staging.  This deliberately excludes QK MMA, softmax, and PV MMA
       * work.  The host benchmark supplies a private sink allocation; this
       * branch is never used by a release candidate.
       */
      if (tb < tile_hi) {
#pragma unroll
        for (int j = 0; j < NLD; ++j) {
          const int i = lane + j * 64;
          const int row = i / VPT;
          const int col = (i - row * VPT) * VPR;
          const volatile uint32_t *k_words =
              reinterpret_cast<const volatile uint32_t *>(
                  cK + (size_t)row * STRIDE + col);
          uint32_t v_word0;
          uint32_t v_word1;
          if constexpr (MXFA_V_TRANSPOSE) {
            const volatile uint16_t *staged_v = cV;
            v_word0 =
                (uint32_t)staged_v[(size_t)(col + 0) * V_STRIDE + row]
                | ((uint32_t)staged_v[(size_t)(col + 1) * V_STRIDE + row]
                   << 16);
            v_word1 =
                (uint32_t)staged_v[(size_t)(col + 2) * V_STRIDE + row]
                | ((uint32_t)staged_v[(size_t)(col + 3) * V_STRIDE + row]
                   << 16);
          } else {
            const volatile uint32_t *v_words =
                reinterpret_cast<const volatile uint32_t *>(
                    cV + (size_t)row * V_STRIDE + col);
            v_word0 = v_words[0];
            v_word1 = v_words[1];
          }
          strip_checksum ^=
              k_words[0] ^ k_words[1] ^ v_word0 ^ v_word1
              ^ (0x7f4a7c15u + (uint32_t)j);
        }
      }
      continue;
#endif
      /* Double buffering overlaps the next global load with the current
       * MMA/softmax work. The compact single-buffer build deliberately skips
       * that overlap so HD=128/W4 stays within C500's 64 KiB limit. */
      if constexpr (!MXFA_SINGLE_BUFFER) {
        const int tbn = tile_lo + (it + 1) * NWARP + warp;
        if (tbn < tile_hi) {
          const int k0 = tbn * KT;
          /* v2: the page values of the next tile are already in registers. */
          const int p_lo = (ps_shift >= 0) ? (k0 >> ps_shift) : (k0 / page_size);
          const int rem = k0 - p_lo * page_size;
#pragma unroll
          for (int j = 0; j < NLD; ++j) {
            int i = lane + j * 64;
            int row = i / VPT;
            int col = (i - row * VPT) * VPR;
            int key = k0 + row;
            kreg[j] = MXFA_V2_LDINIT;
            vreg[j] = MXFA_V2_LDINIT;
            if (key < seq_len) {
              size_t off;
              if (paged && npg_next > 0) {
                const int pg = (ps_shift >= 0)
                                   ? (p_lo + ((rem + row) >> ps_shift))
                                   : (p_lo + (rem + row) / page_size);
                const int blk = pblk_next[pg - p_lo];
                off = kv_offset_from_block(blk, page_size, key, Hkv, D, col);
              } else {
                off = kv_offset(block_table, bt_stride, paged, page_size, bid,
                                key, Hkv, D, col);
              }
#if MXFA_V2_LOAD16
              kreg[j] = *(const V4U *)(kbase + off);
              vreg[j] = *(const V4U *)(vbase + off);
#else
              kreg[j] = *(const V2U *)(kbase + off);
              vreg[j] = *(const V2U *)(vbase + off);
#endif
            }
          }
        }
      }
    }
#endif

    if (tb >= tile_hi) {
      continue;   /* this warp has no work in this group */
    }
    const int k0 = tb * KT;

    /* ---- QK: D[key][query] = sum_d K[key][d] * Q[query][d] ---- */
    float acc_s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dt = 0; dt < MXFA_QK_TILES; ++dt) {
      uint16_t xv[4];
#pragma unroll
      for (int v = 0; v < 4; ++v) xv[v] = cK[cq * STRIDE + dt * 16 + 4 * q4 + v];
      V2 xf = {pk2(xv[0], xv[1]), pk2(xv[2], xv[3])};
      V2 qf = qfrag[dt];
#ifdef MXFA_QFRAG_SMEM
      { uint16_t yv[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) yv[v] = sQ[cq * STRIDE + dt * 16 + 4 * q4 + v];
        qf = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])}; }
#endif
      auto r = __builtin_mxc_mma_16x16x16f16(xf, qf,
                                              {acc_s[0], acc_s[1], acc_s[2], acc_s[3]});
      acc_s[0] = (float)r[0]; acc_s[1] = (float)r[1];
      acc_s[2] = (float)r[2]; acc_s[3] = (float)r[3];
    }
#if MXFA_V3_CPASYNC
    /*
     * The QK has consumed this stage of K, so the slot can be refilled with
     * the tile NS iterations ahead.  Every lane has to be done reading the
     * shared tile before the new copies land on top of it.
     */
    __syncwarp();
    v3_issue_k(it);
#endif

    /* ---- softmax: thread local over 4 consecutive keys ---- */
    if constexpr (STAGE >= 3) {
      float s[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int key = k0 + 4 * q4 + j;
        /* The softmax must use base e.  exp2(s - m) equals exp(s - m) only
         * after the score has been scaled by log2(e): changing the base is NOT
         * a harmless rescaling of the reference point m. */
        s[j] = (key < seq_len) ? acc_s[j] * (scale * 1.4426950408889634f) : -3.0e38f;
      }
      float m_tile = s[0];
#pragma unroll
      for (int j = 1; j < 4; ++j) m_tile = fmaxf(m_tile, s[j]);
      /* The PV MMA sums the 16 keys of the tile INSIDE the tensor core, so the
       * exponent reference has to be shared by the four threads that own those
       * keys (lanes c, c+16, c+32, c+48). */
      if constexpr (STAGE >= 5) {
        m_tile = fmaxf(m_tile, __shfl_xor_sync(FULL_MASK64, m_tile, 16));
        m_tile = fmaxf(m_tile, __shfl_xor_sync(FULL_MASK64, m_tile, 32));
      }
      if (m_tile > m_prev) {
        float corr = __builtin_exp2f(m_prev - m_tile);
        m_prev = m_tile;
        l_prev *= corr;
#ifndef MXFA_NO_RESCALE
#pragma unroll
        for (int dt = 0; dt < DT; ++dt)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc_o[dt][j] *= corr;
#endif
      }
      float lsum = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        p[j] = (s[j] > -1.0e38f) ? __builtin_exp2f(s[j] - m_prev) : 0.f;
        lsum += p[j];
      }
      l_prev += lsum;
    }

    /* ---- PV: D[dim][query] = sum_key V[key][dim] * P[query][key] ---- */
#if MXFA_V3_CPASYNC
    /* The V copies of this tile land in the same window as the K copies. */
    __builtin_mxc_arrive_gvmcnt(V3_WAIT);
    __builtin_mxc_barrier_inst();
    __syncwarp();
#endif
    if constexpr (STAGE >= 4) {
      V2 pfrag = {pk2(fast_f2h(p[0]), fast_f2h(p[1])),
                  pk2(fast_f2h(p[2]), fast_f2h(p[3]))};
#pragma unroll
      for (int dt = 0; dt < MXFA_PV_TILES; ++dt) {
        V2 yf;
        if constexpr (MXFA_V_TRANSPOSE) {
          yf = *(const V2 *)(cV
              + (size_t)(dt * 16 + cq) * V_STRIDE + 4 * q4);
        } else {
          uint16_t yv[4];
#pragma unroll
          for (int v = 0; v < 4; ++v)
            yv[v] = cV[(4 * q4 + v) * STRIDE + dt * 16 + cq];
          yf = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])};
        }
#ifdef MXFA_VFRAG_REG
        yf = {pk2(0x3000, 0x3000), pk2(0x3000, 0x3000)};
#endif
        auto r = __builtin_mxc_mma_16x16x16f16(yf, pfrag,
                                                {acc_o[dt][0], acc_o[dt][1],
                                                 acc_o[dt][2], acc_o[dt][3]});
        acc_o[dt][0] = (float)r[0]; acc_o[dt][1] = (float)r[1];
        acc_o[dt][2] = (float)r[2]; acc_o[dt][3] = (float)r[3];
      }
    }
#if MXFA_V3_CPASYNC
    /* The PV has consumed this stage of V; refill it with the tile that is
     * NS iterations ahead. */
    __syncwarp();
    v3_issue_v(it);
#endif
  }
#if MXFA_V3_CPASYNC
  /* drain the copies that are still in flight */
  __builtin_mxc_arrive_gvmcnt(0);
  __builtin_mxc_barrier_inst();
#endif

#if MXFA_STRIP_COMPUTE
  if (o_scratch != nullptr) {
    volatile uint32_t *sink =
        reinterpret_cast<volatile uint32_t *>(o_scratch);
    const size_t sink_index =
        (((size_t)blockIdx.z * gridDim.y + kvh) * gridDim.x + bid) *
            (size_t)(64 * NWARP) +
        (size_t)tid;
    sink[sink_index] = strip_checksum;
  }
  return;
#endif

  /* ---- reconcile the four threads that share a query head (once) ---- */
  float l_g = l_prev;
  float m_g = m_prev;
  if constexpr (STAGE >= 5) {
    m_g = fmaxf(m_prev, __shfl_xor_sync(FULL_MASK64, m_prev, 16));
    m_g = fmaxf(m_g, __shfl_xor_sync(FULL_MASK64, m_prev, 32));
    l_g = l_prev * __builtin_exp2f(m_prev - m_g);
    l_g += __shfl_xor_sync(FULL_MASK64, l_g, 16);
    l_g += __shfl_xor_sync(FULL_MASK64, l_g, 32);
  }

  /* ---- merge the warps of this CTA (they covered different key ranges) ---- */
  float out_scale = 0.f;
  float *op = nullptr;
  float *lp = nullptr;
  if (num_splits > 1) {
    /* the kv head owns a different set of query heads, so it has to be
     * part of the scratch index: without it the kv heads of one batch
     * race for the same slots and the merge is not reproducible */
    /* the scratch holds the GQ query heads of one kv head; the query
     * index inside the block is the group index, the global query is
     * kvh * GQ + cq */
    const size_t slot = ((size_t)sp * gridDim.x + bid) * gridDim.y + kvh;
    op = o_scratch + slot * GQ * D;
    lp = lse_scratch + slot * GQ * 4;
  }
  if constexpr (NWARP > 1) {
    /* The warps of this CTA covered different key ranges of the same query
     * heads, so their partial results have to be merged.  The K/V shared
     * memory is free at this point and is reused for the exchange. */
    float *ex = (float *)smem;
    float *ml = ex + 64 * NWARP * DT * 4;
    __syncthreads();
    if (lane < 16) {
      ml[(warp * 16 + cq) * 2 + 0] = m_g;
      ml[(warp * 16 + cq) * 2 + 1] = l_g;
    }
    __syncthreads();
    float m_all = ml[cq * 2 + 0];
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
      float mw = ml[(w * 16 + cq) * 2 + 0];
      m_all = fmaxf(m_all, mw);
    }
    float l_all = 0.f;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
      float mw = ml[(w * 16 + cq) * 2 + 0];
      float lw = ml[(w * 16 + cq) * 2 + 1];
      l_all += lw * __builtin_exp2f(mw - m_all);
    }
    float inv_l = (l_all > 0.f) ? (1.f / l_all) : 0.f;
    if constexpr (NWARP == 2) {
      const int other_warp = (warp + 1) % NWARP;
      float m_other = ml[(other_warp * 16 + cq) * 2 + 0];
      float my_scale = __builtin_exp2f(m_g - m_all);
      float other_scale = __builtin_exp2f(m_other - m_all);
      float *mine = ex + (warp * 64 + lane) * DT * 4;
#pragma unroll
      for (int dt = 0; dt < DT; ++dt)
#pragma unroll
        for (int j = 0; j < 4; ++j) mine[dt * 4 + j] = acc_o[dt][j];
      __syncthreads();
      float *other = ex + (other_warp * 64 + lane) * DT * 4;
      /* The two warps visit this branch with reversed add order.  Let one
       * warp publish the shared result to avoid a floating-point write race. */
      if (warp == 0 && cq < GQ) {
        float *dst = (op != nullptr) ? (op + (size_t)cq * D) : nullptr;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
          float sum[4];
#pragma unroll
          for (int j = 0; j < 4; ++j)
            sum[j] = mine[dt * 4 + j] * my_scale
                   + other[dt * 4 + j] * other_scale;
          if (dst != nullptr) {
            /* split path: publish the partial in the reference of the
             * recorded maximum, the combine kernel normalises it */
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[dt * 16 + 4 * q4 + j] = sum[j];
          } else {
            uint16_t ov[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) ov[j] = fast_f2h(sum[j] * inv_l);
            uint16_t *oslot = O + ((size_t)bid * Hq + qbase + cq) * D;
            oslot[dt * 16 + 4 * q4 + 0] = ov[0];
            oslot[dt * 16 + 4 * q4 + 1] = ov[1];
            oslot[dt * 16 + 4 * q4 + 2] = ov[2];
            oslot[dt * 16 + 4 * q4 + 3] = ov[3];
          }
        }
      }
    } else {
      /* NWARP=2 used to be the only valid multi-warp configuration.  For
       * larger CTAs every warp must participate in the output reduction;
       * pairing only with (warp + 1) would silently drop one or more
       * partials. */
      float *mine = ex + (warp * 64 + lane) * DT * 4;
#pragma unroll
      for (int dt = 0; dt < DT; ++dt)
#pragma unroll
        for (int j = 0; j < 4; ++j) mine[dt * 4 + j] = acc_o[dt][j];
      __syncthreads();
      if (warp == 0 && cq < GQ) {
        float *dst = (op != nullptr) ? (op + (size_t)cq * D) : nullptr;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
          float sum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int w = 0; w < NWARP; ++w) {
            float mw = ml[(w * 16 + cq) * 2 + 0];
            float weight = __builtin_exp2f(mw - m_all);
            float *src = ex + (w * 64 + lane) * DT * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j)
              sum[j] += src[dt * 4 + j] * weight;
          }
          if (dst != nullptr) {
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[dt * 16 + 4 * q4 + j] = sum[j];
          } else {
            uint16_t ov[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) ov[j] = fast_f2h(sum[j] * inv_l);
            uint16_t *oslot = O + ((size_t)bid * Hq + qbase + cq) * D;
            oslot[dt * 16 + 4 * q4 + 0] = ov[0];
            oslot[dt * 16 + 4 * q4 + 1] = ov[1];
            oslot[dt * 16 + 4 * q4 + 2] = ov[2];
            oslot[dt * 16 + 4 * q4 + 3] = ov[3];
          }
        }
      }
    }
    if (lp != nullptr && warp == 0 && lane < GQ) {
      lp[(size_t)cq * 4 + 0] = m_all;
      lp[(size_t)cq * 4 + 1] = l_all;
      lp[(size_t)cq * 4 + 2] = (float)gridDim.x;
      lp[(size_t)cq * 4 + 3] = (float)blockIdx.z;
    }
    return;
  }

  /* ---- single warp: write the result or the split partial ---- */
  {
    float inv_l = (l_g > 0.f) ? (1.f / l_g) : 0.f;
    float oscale = inv_l;   /* every thread already uses the shared maximum */
    if (cq < GQ) {
      if (op != nullptr) {
        float *dst = op + (size_t)cq * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt)
#pragma unroll
          for (int j = 0; j < 4; ++j) dst[dt * 16 + 4 * q4 + j] = acc_o[dt][j];
      } else {
        uint16_t *oslot = O + ((size_t)bid * Hq + qbase + cq) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
          uint16_t ov[4];
#pragma unroll
          for (int j = 0; j < 4; ++j)
            ov[j] = fast_f2h(acc_o[dt][j] * oscale);
          oslot[dt * 16 + 4 * q4 + 0] = ov[0];
          oslot[dt * 16 + 4 * q4 + 1] = ov[1];
          oslot[dt * 16 + 4 * q4 + 2] = ov[2];
          oslot[dt * 16 + 4 * q4 + 3] = ov[3];
        }
      }
    }
    if (lp != nullptr && lane < GQ) {
      lp[(size_t)cq * 4 + 0] = m_g;
      lp[(size_t)cq * 4 + 1] = l_g;
      lp[(size_t)cq * 4 + 2] = (float)gridDim.x;
      lp[(size_t)cq * 4 + 3] = (float)blockIdx.z;
    }
  }
}

/* Merge the partial results of the KV split.
 * Each split published its own output scaled by exp2(m_split - M) together
 * with the split's maximum and sum, so the merge is a weighted sum. */
template <int STATIC_SPLITS>
__global__ void mma_combine_kernel(const float *__restrict__ op,
                                   const float *__restrict__ lp,
                                   uint16_t *__restrict__ out,
                                   int B, int Hkv, int GQ, int D,
                                   int num_splits) {
  int total = B * Hkv * GQ * D;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int d = idx % D;
  int q = (idx / D) % GQ;
  int kvh = (idx / (D * GQ)) % Hkv;
  int b = idx / (D * GQ * Hkv);
  float m_all = -3.0e38f;
  if constexpr (STATIC_SPLITS > 0) {
#pragma unroll
    for (int sp = 0; sp < STATIC_SPLITS; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      m_all = fmaxf(m_all, m);
    }
  } else {
    for (int sp = 0; sp < num_splits; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      m_all = fmaxf(m_all, m);
    }
  }
  float l_all = 0.f;
  if constexpr (STATIC_SPLITS > 0) {
#pragma unroll
    for (int sp = 0; sp < STATIC_SPLITS; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      float l = lp[slot * GQ * 4 + (size_t)q * 4 + 1];
      l_all += l * __builtin_exp2f(m - m_all);
    }
  } else {
    for (int sp = 0; sp < num_splits; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      float l = lp[slot * GQ * 4 + (size_t)q * 4 + 1];
      l_all += l * __builtin_exp2f(m - m_all);
    }
  }
  float inv_l = (l_all > 0.f) ? (1.f / l_all) : 0.f;
  float acc = 0.f;
  if constexpr (STATIC_SPLITS > 0) {
#pragma unroll
    for (int sp = 0; sp < STATIC_SPLITS; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      float v = op[(slot * GQ + (size_t)q) * D + d];
      acc += v * __builtin_exp2f(m - m_all);
    }
  } else {
    for (int sp = 0; sp < num_splits; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      float v = op[(slot * GQ + (size_t)q) * D + d];
      acc += v * __builtin_exp2f(m - m_all);
    }
  }
  out[((size_t)b * Hkv + kvh) * GQ * D + (size_t)q * D + d] = fast_f2h(acc * inv_l);
}

#ifndef MXFA_COMBINE_V2
#define MXFA_COMBINE_V2 0
#endif

/* Combine v2 computes the split weights once per (batch, kv head, query head)
 * instead of recomputing the same max/exp/sum for every output dimension.  One
 * C500 warp then walks the head dimension.  It is intentionally compile-time
 * opt-in until its launch overhead and ragged-shape behavior are calibrated. */
template <int STATIC_SPLITS>
__global__ void mma_combine_shared_kernel(const float *__restrict__ op,
                                          const float *__restrict__ lp,
                                          uint16_t *__restrict__ out,
                                          int B, int Hkv, int GQ, int D,
                                          int num_splits) {
  extern __shared__ float weights[];
  const int row = (int)blockIdx.x;
  const int q = row % GQ;
  const int kvh = (row / GQ) % Hkv;
  const int b = row / (GQ * Hkv);
  if (b >= B) return;

  const size_t base = (size_t)row * D;
  float m_all = -3.0e38f;
  if constexpr (STATIC_SPLITS > 0) {
#pragma unroll
    for (int sp = 0; sp < STATIC_SPLITS; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      m_all = fmaxf(m_all, lp[slot * GQ * 4 + (size_t)q * 4 + 0]);
    }
  } else {
    for (int sp = 0; sp < num_splits; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      m_all = fmaxf(m_all, lp[slot * GQ * 4 + (size_t)q * 4 + 0]);
    }
  }

  float l_all = 0.f;
  if constexpr (STATIC_SPLITS > 0) {
#pragma unroll
    for (int sp = 0; sp < STATIC_SPLITS; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      const float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      const float l = lp[slot * GQ * 4 + (size_t)q * 4 + 1];
      l_all += l * __builtin_exp2f(m - m_all);
    }
  } else {
    for (int sp = 0; sp < num_splits; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      const float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      const float l = lp[slot * GQ * 4 + (size_t)q * 4 + 1];
      l_all += l * __builtin_exp2f(m - m_all);
    }
  }

  if (threadIdx.x == 0) {
    const float inv_l = (l_all > 0.f) ? (1.f / l_all) : 0.f;
    if constexpr (STATIC_SPLITS > 0) {
#pragma unroll
      for (int sp = 0; sp < STATIC_SPLITS; ++sp) {
        const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
        const float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
        weights[sp] = __builtin_exp2f(m - m_all) * inv_l;
      }
    } else {
      for (int sp = 0; sp < num_splits; ++sp) {
        const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
        const float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
        weights[sp] = __builtin_exp2f(m - m_all) * inv_l;
      }
    }
  }
  __syncthreads();

  for (int d = (int)threadIdx.x; d < D; d += (int)blockDim.x) {
    float acc = 0.f;
    if constexpr (STATIC_SPLITS > 0) {
#pragma unroll
      for (int sp = 0; sp < STATIC_SPLITS; ++sp) {
        const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
        acc += op[(slot * GQ + (size_t)q) * D + d] * weights[sp];
      }
    } else {
      for (int sp = 0; sp < num_splits; ++sp) {
        const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
        acc += op[(slot * GQ + (size_t)q) * D + d] * weights[sp];
      }
    }
    out[base + d] = fast_f2h(acc);
  }
}

extern "C" void mma_combine_run(const void *o_scratch, const void *lse_scratch,
                                void *O, int B, int Hkv, int GQ, int D,
                                int num_splits, void *stream) {
#if MXFA_COMBINE_V2
  const int blocks = B * Hkv * GQ;
  const int threads = 64;
#define LAUNCH_SHARED(NS) \
  mma_combine_shared_kernel<NS><<<blocks, threads, (NS) * (int)sizeof(float), \
                                  (mcStream_t)stream>>>( \
      (const float *)o_scratch, (const float *)lse_scratch, (uint16_t *)O, \
      B, Hkv, GQ, D, num_splits); return;
  switch (num_splits) {
    case 1: LAUNCH_SHARED(1)
    case 2: LAUNCH_SHARED(2)
    case 4: LAUNCH_SHARED(4)
    case 8: LAUNCH_SHARED(8)
    case 16: LAUNCH_SHARED(16)
    default:
      mma_combine_shared_kernel<0><<<blocks, threads,
                                     num_splits * (int)sizeof(float),
                                     (mcStream_t)stream>>>(
          (const float *)o_scratch, (const float *)lse_scratch, (uint16_t *)O,
          B, Hkv, GQ, D, num_splits);
      return;
  }
#undef LAUNCH_SHARED
#else
  int total = B * Hkv * GQ * D;
  int threads = 256;
  int blocks = (total + threads - 1) / threads;
#define LAUNCH_COMBINE(NS) \
  mma_combine_kernel<NS><<<blocks, threads, 0, (mcStream_t)stream>>>( \
      (const float *)o_scratch, (const float *)lse_scratch, (uint16_t *)O, \
      B, Hkv, GQ, D, num_splits); return;
  switch (num_splits) {
    case 1: LAUNCH_COMBINE(1)
    case 2: LAUNCH_COMBINE(2)
    case 4: LAUNCH_COMBINE(4)
    case 8: LAUNCH_COMBINE(8)
    default:
      mma_combine_kernel<0><<<blocks, threads, 0, (mcStream_t)stream>>>(
          (const float *)o_scratch, (const float *)lse_scratch, (uint16_t *)O,
          B, Hkv, GQ, D, num_splits);
      return;
  }
#undef LAUNCH_COMBINE
#endif
}

/*
 * Keep the scratch indexing and numerical order in one kernel body.  The
 * compile-time variants above only remove the split-count loop/control
 * overhead for the calibrated powers of two; unexpected split counts still
 * use the dynamic fallback rather than becoming an unsupported case.
 */
/*
  Legacy dynamic implementation intentionally removed: STATIC_SPLITS=0 in
  mma_combine_kernel is the fallback.
*/

template <int D, int GQ, int STAGE, int NWARP>
static void launch_mma_decode(const void *Q, const void *K, const void *V, void *O,
                              const void *block_table, const void *seqlens,
                              int B, int S, int Hq, int Hkv, int page_size,
                              int bt_stride, int split_id, int num_splits,
                              void *o_scratch, void *lse_scratch,
                              float scale, void *stream) {
  constexpr int STRIDE = D + MXFA_STRIDE_PAD;
  constexpr int V_STRIDE = MXFA_V_TRANSPOSE ? (16 + 16) : STRIDE;
  constexpr int V_ROWS = MXFA_V_TRANSPOSE ? D : 16;
#if MXFA_V3_CPASYNC
  constexpr int BUFFER_COUNT = MXFA_V3_STAGES;
  constexpr int NS_LAUNCH = MXFA_V3_STAGES;
#else
  constexpr int BUFFER_COUNT = MXFA_SINGLE_BUFFER ? 1 : 2;
  constexpr int NS_LAUNCH = 1;
#endif
  constexpr int Q_ROWS = MXFA_Q_IN_K_BUFFER ? 0 : 16;
  constexpr int DT = D / 16;
#if MXFA_V3_CPASYNC
  constexpr int V3_RING = MXFA_V3_NEXT_POW2(NS_LAUNCH + 2);
  constexpr int V3_SLOTS = MXFA_V2_MAXPAGES + 1;
  constexpr int V3_INTS = NWARP * V3_RING * V3_SLOTS;
  constexpr int V3_PAD = (4 - (V3_INTS % 4)) % 4;
  constexpr int V3_BYTES = (V3_INTS + V3_PAD) * 4;
#else
  constexpr int V3_BYTES = 0;
#endif
  constexpr int STAGING_SMEM =
      (BUFFER_COUNT * NWARP * 16 * STRIDE
       + BUFFER_COUNT * NWARP * V_ROWS * V_STRIDE
       + Q_ROWS * STRIDE)
      * (int)sizeof(uint16_t) + V3_BYTES;
  constexpr int REDUCTION_SMEM =
      NWARP > 1
      ? (64 * NWARP * DT * 4 + NWARP * 16 * 2) * (int)sizeof(float)
      : 0;
  constexpr int SMEM =
      STAGING_SMEM > REDUCTION_SMEM ? STAGING_SMEM : REDUCTION_SMEM;
  dim3 grid(B, Hkv, num_splits);
  mma_decode_kernel<D, GQ, STAGE, NWARP><<<grid, 64 * NWARP, SMEM, (mcStream_t)stream>>>(
      (const uint16_t *)Q, (const uint16_t *)K, (const uint16_t *)V,
      (uint16_t *)O, (const int *)block_table, (const int *)seqlens,
      (float *)o_scratch, (float *)lse_scratch,
      S, Hq, Hkv, page_size, bt_stride, split_id, num_splits, scale);
}

#ifndef MXFA_NWARP
#define MXFA_NWARP 1
#endif

extern "C" void mma_decode_dispatch(const void *Q, const void *K, const void *V,
                                     void *O, int B, int S, int Hq, int Hkv,
                                     int D, int gq, float scale, int stage,
                                     const void *block_table,
                                     const void *seqlens, int page_size,
                                     int bt_stride, int split_id, int num_splits,
                                     void *o_scratch, void *lse_scratch,
                                     void *stream) {
#define LAUNCH(d, g, s, w) \
  launch_mma_decode<d, g, s, w>(Q, K, V, O, block_table, seqlens, B, S, Hq, Hkv, \
                                page_size, bt_stride, split_id, num_splits, \
                                o_scratch, lse_scratch, scale, stream); return;
#define LAUNCH_STAGE(d, g) \
  switch (stage) { \
    case 0: LAUNCH(d, g, 0, MXFA_NWARP) \
    case 1: LAUNCH(d, g, 1, MXFA_NWARP) \
    case 2: LAUNCH(d, g, 2, MXFA_NWARP) \
    case 3: LAUNCH(d, g, 3, MXFA_NWARP) \
    case 4: LAUNCH(d, g, 4, MXFA_NWARP) \
    default: LAUNCH(d, g, 5, MXFA_NWARP) \
  }
  if (D == 128) {
    switch (gq) {
      case 1: LAUNCH_STAGE(128, 1)
      case 2: LAUNCH_STAGE(128, 2)
      case 4: LAUNCH_STAGE(128, 4)
      case 8: LAUNCH_STAGE(128, 8)
      default: break;
    }
  }
  if (D == 64) {
    switch (gq) {
      case 1: LAUNCH_STAGE(64, 1)
      case 2: LAUNCH_STAGE(64, 2)
      case 4: LAUNCH_STAGE(64, 4)
      case 8: LAUNCH_STAGE(64, 8)
      default: break;
    }
  }
#undef LAUNCH_STAGE
#undef LAUNCH
}
