/**
 * mma_decode_kernel_v7.cpp - tensor-core (MACA 16x16x16) decode prototype, v7.
 *
 * v7 replaces the staging path of v4 and nothing else: the arithmetic, the
 * softmax, the split/combine machinery and the output are the ones of v4.
 *
 * Why a new kernel at all:
 *
 *  1. The CTA-wide barrier was measured to be expensive.  Every warp of a CTA
 *     owns its own key tile and its own staging buffer, so the only barrier
 *     the tile loop needs is a warp barrier.  Replacing __syncthreads() with
 *     __syncwarp() lifted the hd128 champion from 665 GB/s to 798 GB/s on the
 *     C500 (2026-11-27, batch 64 / seqlen 8192 / gq 8, split 2).
 *
 *  2. The remaining gap to the vendor (MetaX FA2, 1374 GB/s on the same
 *     shape) is in the movement path.  v4 stages a tile through the register
 *     file; C500 also has a bulk copy that moves the same bytes from global
 *     straight into shared memory.  The probe in
 *     docs/C500_BSM_COPY_SEMANTICS_20261127.md measured its contract: one
 *     instruction writes ONE contiguous block that starts at the destination
 *     of lane 0, and a false predicate zeroes the destination.
 *
 *  3. That contiguity requirement and the MMA fragment gather pull in
 *     opposite directions, and the tile layout below is what makes both hold:
 *     no row padding, and the unit index inside a row is XORed with the row
 *     index.  The copy loads the unit that the swizzle puts back at the
 *     contiguous position, a row is still covered by consecutive lanes (so the
 *     global reads stay coalesced), and the sixteen lanes of a quarter warp
 *     reach sixteen different units (so the gather is conflict free, where
 *     v4's padded tile put sixteen keys into four banks).
 *
 * The pipeline is the one of the in-house M1 kernel: the copies of a tile are
 * issued as two groups (all K copies, then all V copies), the counted wait
 * __builtin_mxc_arrive_gvmcnt(N) reports when the oldest group has landed,
 * and the copies of the tile after next are issued into the buffer that was
 * just consumed.
 *
 * Build knobs:
 *   MXFA_V7_UNIT    halves per copy unit: 8 -> 16 B copy, 4 -> 8 B copy
 *   MXFA_V7_STAGES  tiles in flight per warp
 *   MXFA_NWARP      warps per CTA
 */
#include <mc_runtime.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

/* Softmax exponent in the log2 domain.
 *
 * Measured on C500 (b64/s8192/gq8/hd128, MXFA_EXP2_NOP diagnostic build): the
 * exponent accounts for < 0.1% of the kernel time (3.196 ms without it vs
 * 3.198 ms with it), because the four exponents of a key tile are independent
 * and the compiler pipelines them behind the memory traffic.  The exponent is
 * therefore *not* the bottleneck of the decode kernel and must not be traded
 * against the staging path.
 *
 * __builtin_exp2f measured faster than __expf(x*ln2) on this device
 * (2.88 ms vs 3.20 ms), so the libdevice expansion is kept.
 */
static __device__ __forceinline__ float fa_exp2(float x) {
#if defined(MXFA_EXP2_NOP)
  /* Diagnostic build only: removes the exponent from the hot loop to measure
   * how much of the kernel time it accounts for.  Results are not correct. */
  (void)x;
  return 1.0f;
#elif defined(MXFA_NAT_DOMAIN)
  /* Natural-domain variant: the softmax scores stay in the base-e domain, so
   * the exponent becomes __expf(s - m) with no scaling in between.  That is
   * the exact shape the compiler turns into the fused hardware
   * llvm.mxc.expadd.f32.i32 (exp and the running-maximum subtraction in one
   * instruction). */
  return __expf(x);
#else
  return __builtin_exp2f(x);
#endif
}

#ifndef MXFA_NATIVE_HALF_CONVERT
#define MXFA_NATIVE_HALF_CONVERT 0
#endif

#if MXFA_NATIVE_HALF_CONVERT
#include <common/maca_fp16.h>
#endif

using V2 = __NATIVE_VECTOR__(2, uint32_t);
typedef __NATIVE_VECTOR__(4, int) V4;
typedef __NATIVE_VECTOR__(2, unsigned int) V2U;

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
/* 1 = hoist the block-table lookup out of the staging loop, 0 = keep the
 * frozen v1 lookup.  Measured: the hoist costs about 11 % on its own. */
#ifndef MXFA_V2_PREFETCH
#define MXFA_V2_PREFETCH 1
#endif

/* v4: scalar page ids instead of a runtime-indexed local array.
 *
 * MEASURED AND REJECTED.  Keeping the page ids of a tile in two scalar
 * registers removes the per-element integer division and the dependent
 * block-table load, but it also keeps six page-id scalars alive across the
 * pipeline.  `mxcc -resource-usage` shows that this costs 6 extra vector
 * registers, which drops the occupancy estimate of the head_dim 128 decode
 * kernel from 7 to 6 warps per processing element.  On an HBM-bound kernel
 * that is 17 % fewer resident warps and therefore fewer bytes in flight.
 *
 * Measured in one session, by two independent methods: 5.9 % slower on
 * head_dim 128 and 13.4 % slower on head_dim 64 than the same build with the
 * frozen per-element lookup.  The default is therefore 0.
 */
#ifndef MXFA_V4_SCALAR_PAGE
#define MXFA_V4_SCALAR_PAGE 0
#endif
/* v4: issue the next tile's loads before the current tile's MMA.
 * This is the change that carries the gain (6.9 % on head_dim 128, 6.5 % on
 * head_dim 64 against the same build without it). */
#ifndef MXFA_V4_REGPREFETCH
#define MXFA_V4_REGPREFETCH 1
#endif
/* v4: prefetch depth of the register staging pipeline.
 *
 * Depth 1 (default) keeps one tile in flight: the loads of tile t+1 are issued
 * before the MMA of tile t and are published into shared memory at the end of
 * the iteration, so the HBM latency of a tile overlaps with the arithmetic of
 * the previous one.  One tile is 4 K loads + 4 V loads of 16 B per thread, i.e.
 * 128 B of outstanding memory traffic per thread.
 *
 * Depth 2 keeps two tiles in flight (256 B per thread) and needs a third set of
 * page ids, because the page id of tile t+3 is resolved while tile t+2 is
 * still in flight.  The extra staging registers cost 32 registers per thread,
 * which on head_dim 128 leaves the resident CTA count per PEU unchanged
 * (2 CTAs of 192 threads at 286 registers).  The motivation is the measured
 * scaling of the achieved bandwidth with the bytes in flight: the C500 read
 * peak is 1611 GB/s at roughly 128 KB in flight per PEU, while the depth-1
 * kernel keeps about 49 KB per PEU (6 warps/PEU) and reaches 41 % of the peak.
 */
#ifndef MXFA_V4_PREFETCH_DEPTH
#define MXFA_V4_PREFETCH_DEPTH 1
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

/* ---------------------------------------------------------------------------
 * v4: page-table helpers.
 *
 * A key tile of KT keys spans at most two pages when the page size is at
 * least KT, so the page ids of the tile fit into two scalar registers.  The
 * page index of the key at row `row` inside the tile is then
 *
 *     p_lo + ((rem + row) >= page_size)
 *
 * where `rem` is the offset of the tile's first key inside its page.  That
 * is a compare, not an integer division, and it needs no array, so the
 * compiler can keep everything in registers.
 * ------------------------------------------------------------------------- */
static __device__ __forceinline__ void load_page_ids(
    const int *__restrict__ block_table, int bt_base, int bt_stride, bool paged,
    int page_size, int ps_shift, int k0, int &p_lo, int &blk0, int &blk1) {
  p_lo = (ps_shift >= 0) ? (k0 >> ps_shift) : (k0 / page_size);
  blk0 = 0;
  blk1 = 0;
  if (!paged) return;
  if (p_lo >= 0 && p_lo < bt_stride) blk0 = block_table[bt_base + p_lo];
  if (p_lo + 1 >= 0 && p_lo + 1 < bt_stride) blk1 = block_table[bt_base + p_lo + 1];
}
/* ---------------------------------------------------------------------------
 * v7: the bulk-copy staging path with a swizzled tile.
 *
 * What v4 measured, and what this changes:
 *
 *  1. v4 staged a KV tile through the register file: a global load into
 *     staging registers, then a shared store.  C500 also has a bulk copy
 *     (`__builtin_mxc_ldg_b128_bsm*` / `..._b64_bsm*`) that moves the same
 *     bytes from global straight into shared memory.  Probe #3 in
 *     docs/C500_BSM_COPY_SEMANTICS_20261127.md measured that one such
 *     instruction writes ONE contiguous block that starts at the destination
 *     of lane 0, and that a false predicate zeroes the destination.
 *
 *  2. That contiguity requirement is what decides the tile layout.  The MMA
 *     fragment gather wants the four contraction elements of one key next to
 *     each other, and the copy wants the units of a row next to each other.
 *     Both hold at once when the tile has no row padding and the unit index
 *     inside a row is XORed with the row index:
 *
 *        stored half of (row r, logical unit u) = r*D + (u ^ (r & mask))*UNIT
 *
 *     The copy then has to load the unit that the swizzle puts back at the
 *     contiguous position, i.e. lane l loads unit (l % UPR) ^ (row & mask).
 *     A row is still covered by UPR consecutive lanes, so the global reads
 *     stay coalesced.
 *
 *  3. The gather is conflict free with this layout: the sixteen lanes of a
 *     quarter warp reach sixteen different units, so the eight bytes they
 *     read cover all thirty-two banks.  (v4's padded tile put the sixteen
 *     keys of a row into four banks, a four-way conflict.)
 *
 * The pipeline is the one of the in-house M1 kernel: the copies of a tile
 * are issued as two groups (all K copies, then all V copies), the counted
 * wait `__builtin_mxc_arrive_gvmcnt(N)` tells the warp when the oldest group
 * has landed, and the copies of the tile after next are issued into the
 * buffer that was just consumed.
 * ------------------------------------------------------------------------- */
#ifndef MXFA_V7_UNIT
#define MXFA_V7_UNIT 8      /* halves per copy unit: 8 -> 16 B copy, 4 -> 8 B copy */
#endif
#ifndef MXFA_V7_STAGES
#define MXFA_V7_STAGES 2    /* tiles in flight per warp */
#endif
/* 0 = __syncwarp (warp level), 1 = __builtin_mxc_barrier_inst (the barrier
 * the bulk-copy probe used after the counted wait). */
#ifndef MXFA_V7_BARRIER_MODE
#define MXFA_V7_BARRIER_MODE 0
#endif
/* 1 = the copy counter is per warp, 2 = the counter is shared by the CTA and
 * the wait counts have to be scaled by the number of warps. */
#ifndef MXFA_V7_WAIT_SCOPE
#define MXFA_V7_WAIT_SCOPE 1
#endif
/* 0 = the bulk copy (global -> shared), 1 = the register staging of v4. */
#ifndef MXFA_V7_STAGING
#define MXFA_V7_STAGING 0
#endif

#if MXFA_V7_UNIT == 8
typedef V4 V7LD_T;
#define V7LD_INIT {0, 0, 0, 0}
#else
typedef V2I7 V7LD_T;
#define V7LD_INIT {0, 0}
#endif

#if MXFA_V7_WAIT_SCOPE
#define V7_WAIT_FACTOR NWARP
#else
#define V7_WAIT_FACTOR 1
#endif

#if MXFA_V7_BARRIER_MODE
#define V7_BARRIER() __builtin_mxc_barrier_inst()
#else
#define V7_BARRIER() __syncwarp()
#endif

typedef __NATIVE_VECTOR__(2, int) V2I7;

/* Copy one unit of a tile from global into shared memory.
 *
 * `dst` is the destination of THIS lane.  The hardware ignores the per-lane
 * destination and writes the block that starts at the destination of lane 0,
 * so the caller has to hand every lane the address of its own unit in the
 * *stored* order, which is contiguous across the lanes of one instruction.
 */
template <int UNIT>
static __device__ __forceinline__ void v7_copy_unit(void *dst, const void *src, bool pred) {
  if (UNIT == 8) {
    __builtin_mxc_ldg_b128_bsm_predicator((V4 *)dst, (V4 *)src, 0, true, true, false, true,
                                          pred, 1, MACA_ICMP_EQ);
  } else {
    __builtin_mxc_ldg_b64_bsm_predicator((V2I7 *)dst, (V2I7 *)src, 0, true, true, false, true,
                                         pred, 1, MACA_ICMP_EQ);
  }
}

/* Issue the copies of one key tile.
 *
 * The tile covers KT keys and D halves per key.  One copy instruction moves
 * 64 units, and ROWS_PER_INSTR = 64 / UPR of them, so the instruction covers
 * whole rows and its destination block is contiguous.
 */
template <int D, int KT, int UNIT, int UPR, int ROWS_PER_INSTR, int NINSTR>
static __device__ __forceinline__ void v7_copy_tile(
    uint16_t *dst_tile, const uint16_t *gbase, int k0, int seq_len, int Hkv,
    int page_size, int ps_shift, int p_lo, int blk0, int blk1, bool two_page,
    bool paged, const int *__restrict__ block_table, int bt_base, int lane,
    bool tile_valid) {
#pragma unroll
  for (int j = 0; j < NINSTR; ++j) {
    const int row = j * ROWS_PER_INSTR + lane / UPR;
    const int unit = (lane % UPR) ^ (row & (UPR - 1));
    const int key = k0 + row;
    const bool ok = tile_valid && (key < seq_len);
    size_t off = 0;
    if (ok) {
      int slot = key;
      int blk = 0;
      if (paged) {
        const int pg = (ps_shift >= 0) ? (key >> ps_shift) : (key / page_size);
        slot = key - pg * page_size;
        if (two_page) {
          blk = (pg == p_lo) ? blk0 : blk1;
        } else {
          blk = block_table[bt_base + pg];
        }
      }
      off = ((size_t)blk * page_size + slot) * (size_t)Hkv * D + (size_t)unit * UNIT;
    }
    /* the destination of this lane in the stored order: contiguous over the
     * lanes of the instruction, which is what the bulk copy needs */
    uint16_t *dst = dst_tile + (size_t)(j * 64 + lane) * UNIT;
    v7_copy_unit<UNIT>(dst, gbase + off, ok);
  }
}

/* ---------------------------------------------------------------------------
 * The register staging path of v7 (MXFA_V7_STAGING = 1).
 *
 * It is the path of v4 - the tile is loaded into staging registers and
 * published into the shared buffer afterwards - but the destination is the
 * swizzled layout, so the fragment gather is conflict free.
 * ------------------------------------------------------------------------- */
template <int D, int KT, int UNIT, int VPT, int NLD, typename LD>
static __device__ __forceinline__ void v7_stage_tile(
    const uint16_t *kbase, const uint16_t *vbase, int k0, int seq_len, int Hkv,
    int page_size, int ps_shift, bool paged, const int *__restrict__ block_table,
    int bt_base, int lane, bool valid, LD *kreg, LD *vreg) {
  const LD zero = {0};
#pragma unroll
  for (int j = 0; j < NLD; ++j) {
    const int i = lane + j * 64;
    const int row = i / VPT;
    const int unit = i % VPT;
    const int key = k0 + row;
    const bool ok = valid && (key < seq_len);
    size_t off = 0;
    if (ok) {
      int slot = key;
      int blk = 0;
      if (paged) {
        const int pg = (ps_shift >= 0) ? (key >> ps_shift) : (key / page_size);
        slot = key - pg * page_size;
        blk = block_table[bt_base + pg];
      }
      off = ((size_t)blk * page_size + slot) * (size_t)Hkv * D + (size_t)unit * UNIT;
    }
    kreg[j] = zero;
    vreg[j] = zero;
    if (ok) {
      kreg[j] = *(const LD *)(kbase + off);
      vreg[j] = *(const LD *)(vbase + off);
    }
  }
}

template <int D, int KT, int UNIT, int UPR, int VPT, int NLD, typename LD>
static __device__ __forceinline__ void v7_publish_tile(
    uint16_t *sK, uint16_t *sV, size_t stage_off, int lane, const LD *kreg,
    const LD *vreg) {
#pragma unroll
  for (int j = 0; j < NLD; ++j) {
    const int i = lane + j * 64;
    const int row = i / VPT;
    const int unit = i % VPT;
    const int swz = unit ^ (row & (UPR - 1));
    *(LD *)(sK + stage_off + (size_t)row * D + (size_t)swz * UNIT) = kreg[j];
    *(LD *)(sV + stage_off + (size_t)row * D + (size_t)swz * UNIT) = vreg[j];
  }
}

template <int D, int GQ, int STAGE, int NWARP>
__global__ __launch_bounds__(64 * NWARP) void mma_decode_kernel(
    const uint16_t *__restrict__ Q, const uint16_t *__restrict__ K,
    const uint16_t *__restrict__ V, uint16_t *__restrict__ O,
    const int *__restrict__ block_table, const int *__restrict__ seqlens,
    float *__restrict__ o_scratch, float *__restrict__ lse_scratch,
    int S, int Hq, int Hkv, int page_size, int bt_stride,
    int split_id, int num_splits, float scale) {
  constexpr int KT = 16;             /* keys per tile                                */
  constexpr int DT = D / 16;         /* dim tiles                                   */
  constexpr int UNIT = MXFA_V7_UNIT; /* halves per copy unit                         */
  constexpr int UPR = D / UNIT;      /* units per key row                            */
  constexpr int ROWS_PER_INSTR = 64 / UPR;
  constexpr int NINSTR = (KT * UPR) / 64;   /* copy instructions per tile            */
  constexpr int STAGES = MXFA_V7_STAGES;    /* tiles in flight per warp             */
  constexpr int G = 2 * NINSTR;            /* copies per tile: K group + V group     */
  /* The counted wait returns once at most N copies are still outstanding.
   * Before the QK MMA the K group of this tile has to have landed, so the
   * copies that may still be in flight are the V group of this tile and the
   * whole of the next tile.  Before the PV MMA only the next tile may still
   * be in flight. */
  constexpr int WAIT_K = ((G - NINSTR) + (STAGES - 1) * G) * V7_WAIT_FACTOR;
  constexpr int WAIT_V = ((STAGES - 1) * G) * V7_WAIT_FACTOR;
  static_assert(UPR * UNIT == D, "the copy unit has to divide the head dim");
  static_assert(64 % UPR == 0, "a copy instruction has to cover whole rows");
  static_assert(NINSTR * ROWS_PER_INSTR == KT, "a tile has to be covered exactly");
  static_assert((UPR & (UPR - 1)) == 0, "the swizzle needs a power of two");
  static_assert(STAGES >= 1, "at least one tile has to be in flight");

  const int tid = threadIdx.x;
  const int warp = tid >> 6;
  const int lane = tid & 63;
  const int q4 = lane >> 4;
  const int cq = lane & 15;
  const int bid = blockIdx.x;
  const int kvh = blockIdx.y;
  const int qbase = kvh * GQ;

  extern __shared__ uint16_t smem[];
  uint16_t *sK = smem;                                  /* [STAGES*NWARP][KT][D] */
  uint16_t *sV = sK + STAGES * NWARP * KT * D;
  uint16_t *sQ = sV + STAGES * NWARP * KT * D;          /* [16][D]              */

  /* ---- load Q (once, shared by every warp) ---- */
  {
    const uint16_t *qsrc = Q + (size_t)bid * Hq * D + (size_t)qbase * D;
    for (int i = tid; i < 16 * D; i += 64 * NWARP) {
      int row = i / D, col = i - row * D;
      sQ[row * D + col] = (row < GQ) ? qsrc[(size_t)row * D + col] : (uint16_t)0;
    }
  }
  __syncthreads();

  /* ---- Q fragments stay in registers for the whole sequence ---- */
  V2 qfrag[DT];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    uint16_t yv[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) yv[v] = sQ[cq * D + dt * 16 + 4 * q4 + v];
    qfrag[dt] = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])};
  }

  const bool paged = block_table != nullptr;
  const int seq_len = (seqlens != nullptr) ? seqlens[bid] : S;
  const uint16_t *kbase = paged
      ? (K + (size_t)kvh * D)
      : (K + ((size_t)bid * S) * Hkv * D + (size_t)kvh * D);
  const uint16_t *vbase = paged
      ? (V + (size_t)kvh * D)
      : (V + ((size_t)bid * S) * Hkv * D + (size_t)kvh * D);
  const int ntiles = (seq_len + KT - 1) / KT;
  const int sp = (num_splits > 1) ? (int)blockIdx.z : split_id;
  const int tiles_per_split = (ntiles + num_splits - 1) / num_splits;
  const int tile_lo = sp * tiles_per_split;
  const int tile_hi = (tile_lo + tiles_per_split < ntiles)
                       ? (tile_lo + tiles_per_split) : ntiles;
  const int ngroups = (tile_hi - tile_lo + NWARP - 1) / NWARP;

  const int ps_shift = (page_size > 0 && (page_size & (page_size - 1)) == 0)
                           ? (__ffs(page_size) - 1) : -1;
  const int bt_base = (int)((size_t)bid * bt_stride);
  const bool two_page = (page_size >= KT);

  float acc_o[DT][4];
#pragma unroll
  for (int dt = 0; dt < DT; ++dt)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_o[dt][j] = 0.f;
  float m_prev = -3.0e38f;
  float l_prev = 0.f;
  float p[4] = {0.f, 0.f, 0.f, 0.f};

  /* ---------------------------------------------------------------------
   * The two staging paths of v7 share the tile layout, the fragment gather
   * and the pipeline, so the copy engine is the only variable.
   *
   * MXFA_V7_STAGING = 0 : the bulk copy (global -> shared, no register
   *                       round trip), two groups per tile (K then V) and a
   *                       counted wait per group.
   * MXFA_V7_STAGING = 1 : the path of v4 (global -> staging registers ->
   *                       shared store), published at the end of the
   *                       iteration into the buffer of the next one.
   * ------------------------------------------------------------------- */
#if MXFA_V7_STAGING
  constexpr int VPR = UNIT;              /* halves per staging load          */
  constexpr int VPT = D / VPR;           /* staging loads per key row        */
  constexpr int NLD = KT * VPT / 64;     /* staging loads per thread per tile */
  typedef V7LD_T V7LD;
  V7LD kreg[NLD], vreg[NLD];

  /* the first tile is staged and published before the loop */
  {
    const int tb = tile_lo + warp;
    v7_stage_tile<D, KT, UNIT, VPT, NLD, V7LD>(
        kbase, vbase, tb * KT, seq_len, Hkv, page_size, ps_shift, paged,
        block_table, bt_base, lane, tb < tile_hi, kreg, vreg);
    v7_publish_tile<D, KT, UNIT, UPR, VPT, NLD, V7LD>(
        sK, sV, (size_t)warp * KT * D, lane, kreg, vreg);
    V7_BARRIER();
  }

  for (int it = 0; it < ngroups; ++it) {
    const int tb = tile_lo + it * NWARP + warp;
    const int stage = (it % STAGES) * NWARP + warp;
    uint16_t *cK = sK + (size_t)stage * KT * D;
    uint16_t *cV = sV + (size_t)stage * KT * D;

    /* the loads of the next tile are issued before the MMA of this one */
    const int tb_next = tb + NWARP;
    const bool has_next = (it + 1 < ngroups) && (tb_next < tile_hi);
    if (it + 1 < ngroups) {
      v7_stage_tile<D, KT, UNIT, VPT, NLD, V7LD>(
          kbase, vbase, tb_next * KT, seq_len, Hkv, page_size, ps_shift, paged,
          block_table, bt_base, lane, tb_next < tile_hi, kreg, vreg);
    }

    if (tb < tile_hi) {
      /* ---- QK: D[key][query] = sum_d K[key][d] * Q[query][d] ---- */
      float acc_s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int dt = 0; dt < DT; ++dt) {
        const int kdim = dt * 16 + 4 * q4;
        const int kunit = kdim / UNIT;
        const int koff = kdim % UNIT;
        const int kswz = kunit ^ (cq & (UPR - 1));
        const V2 xf = *(const V2 *)(cK + (size_t)cq * D + (size_t)kswz * UNIT + koff);
        auto r = __builtin_mxc_mma_16x16x16f16(xf, qfrag[dt],
                                                {acc_s[0], acc_s[1], acc_s[2], acc_s[3]});
        acc_s[0] = (float)r[0]; acc_s[1] = (float)r[1];
        acc_s[2] = (float)r[2]; acc_s[3] = (float)r[3];
      }

      /* ---- softmax ---- */
      float s[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int key = tb * KT + 4 * q4 + j;
        s[j] = (key < seq_len) ? acc_s[j] * (scale * 1.4426950408889634f) : -3.0e38f;
      }
      float m_tile = s[0];
#pragma unroll
      for (int j = 1; j < 4; ++j) m_tile = fmaxf(m_tile, s[j]);
      m_tile = fmaxf(m_tile, __shfl_xor_sync(FULL_MASK64, m_tile, 16));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(FULL_MASK64, m_tile, 32));
      if (m_tile > m_prev) {
        float corr = fa_exp2(m_prev - m_tile);
        m_prev = m_tile;
        l_prev *= corr;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc_o[dt][j] *= corr;
      }
      float lsum = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        p[j] = (s[j] > -1.0e38f) ? fa_exp2(s[j] - m_prev) : 0.f;
        lsum += p[j];
      }
      l_prev += lsum;

      /* ---- PV: D[dim][query] = sum_key V[key][dim] * P[query][key] ---- */
      const V2 pfrag = {pk2(fast_f2h(p[0]), fast_f2h(p[1])),
                        pk2(fast_f2h(p[2]), fast_f2h(p[3]))};
#pragma unroll
      for (int dt = 0; dt < DT; ++dt) {
        uint16_t yv[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const int row = 4 * q4 + v;
          const int dim = dt * 16 + cq;
          const int vswz = (dim / UNIT) ^ (row & (UPR - 1));
          yv[v] = cV[(size_t)row * D + (size_t)vswz * UNIT + (dim % UNIT)];
        }
        const V2 yf = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])};
        auto r = __builtin_mxc_mma_16x16x16f16(yf, pfrag,
                                                {acc_o[dt][0], acc_o[dt][1],
                                                 acc_o[dt][2], acc_o[dt][3]});
        acc_o[dt][0] = (float)r[0]; acc_o[dt][1] = (float)r[1];
        acc_o[dt][2] = (float)r[2]; acc_o[dt][3] = (float)r[3];
      }
    }

    /* ---- publish the staged tile into the buffer of the next iteration ---- */
    if (it + 1 < ngroups) {
      const size_t stage_next = (size_t)(((it + 1) % STAGES) * NWARP + warp) * KT * D;
      v7_publish_tile<D, KT, UNIT, UPR, VPT, NLD, V7LD>(
          sK, sV, stage_next, lane, kreg, vreg);
      V7_BARRIER();
    }
  }
#else
  /* page ids of the tiles in flight and of the tile that is loaded next */
  int pgA = 0, bA0 = 0, bA1 = 0;   /* the tile this iteration computes  */
  int pgB = 0, bB0 = 0, bB1 = 0;   /* the tile that is in flight        */
  int pgC = 0, bC0 = 0, bC1 = 0;   /* the tile that is loaded next      */

  const int tb0 = tile_lo + warp;
  const int tb1 = tile_lo + NWARP + warp;
  load_page_ids(block_table, bt_base, bt_stride, paged, page_size, ps_shift,
                tb0 * KT, pgA, bA0, bA1);
  load_page_ids(block_table, bt_base, bt_stride, paged, page_size, ps_shift,
                tb1 * KT, pgB, bB0, bB1);

  /* ---- prologue: issue the copies of the first tiles ---- */
  {
    const uint16_t *kdst = sK + (size_t)warp * KT * D;
    const uint16_t *vdst = sV + (size_t)warp * KT * D;
    v7_copy_tile<D, KT, UNIT, UPR, ROWS_PER_INSTR, NINSTR>(
        (uint16_t *)kdst, kbase, tb0 * KT, seq_len, Hkv, page_size, ps_shift,
        pgA, bA0, bA1, two_page, paged, block_table, bt_base, lane,
        tb0 < tile_hi);
    v7_copy_tile<D, KT, UNIT, UPR, ROWS_PER_INSTR, NINSTR>(
        (uint16_t *)vdst, vbase, tb0 * KT, seq_len, Hkv, page_size, ps_shift,
        pgA, bA0, bA1, two_page, paged, block_table, bt_base, lane,
        tb0 < tile_hi);
    if (STAGES > 1) {
      const uint16_t *kdst1 = sK + (size_t)(NWARP + warp) * KT * D;
      const uint16_t *vdst1 = sV + (size_t)(NWARP + warp) * KT * D;
      v7_copy_tile<D, KT, UNIT, UPR, ROWS_PER_INSTR, NINSTR>(
          (uint16_t *)kdst1, kbase, tb1 * KT, seq_len, Hkv, page_size, ps_shift,
          pgB, bB0, bB1, two_page, paged, block_table, bt_base, lane,
          tb1 < tile_hi);
      v7_copy_tile<D, KT, UNIT, UPR, ROWS_PER_INSTR, NINSTR>(
          (uint16_t *)vdst1, vbase, tb1 * KT, seq_len, Hkv, page_size, ps_shift,
          pgB, bB0, bB1, two_page, paged, block_table, bt_base, lane,
          tb1 < tile_hi);
    }
  }

  for (int it = 0; it < ngroups; ++it) {
    const int tb = tile_lo + it * NWARP + warp;
    const int stage = (it % STAGES) * NWARP + warp;
    uint16_t *cK = sK + (size_t)stage * KT * D;
    uint16_t *cV = sV + (size_t)stage * KT * D;

    /* the K group of this tile has to have landed */
    __builtin_mxc_arrive_gvmcnt(WAIT_K);
    V7_BARRIER();

    if (tb < tile_hi) {
      /* ---- QK: D[key][query] = sum_d K[key][d] * Q[query][d] ---- */
      float acc_s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int dt = 0; dt < DT; ++dt) {
        const int kdim = dt * 16 + 4 * q4;
        const int kunit = kdim / UNIT;
        const int koff = kdim % UNIT;
        const int kswz = kunit ^ (cq & (UPR - 1));
        const V2 xf = *(const V2 *)(cK + (size_t)cq * D + (size_t)kswz * UNIT + koff);
        auto r = __builtin_mxc_mma_16x16x16f16(xf, qfrag[dt],
                                                {acc_s[0], acc_s[1], acc_s[2], acc_s[3]});
        acc_s[0] = (float)r[0]; acc_s[1] = (float)r[1];
        acc_s[2] = (float)r[2]; acc_s[3] = (float)r[3];
      }

      /* ---- softmax ---- */
      float s[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int key = tb * KT + 4 * q4 + j;
        s[j] = (key < seq_len) ? acc_s[j] * (scale * 1.4426950408889634f) : -3.0e38f;
      }
      float m_tile = s[0];
#pragma unroll
      for (int j = 1; j < 4; ++j) m_tile = fmaxf(m_tile, s[j]);
      /* the PV MMA sums the 16 keys of the tile inside the tensor core, so the
       * exponent reference is shared by the four threads that own those keys */
      m_tile = fmaxf(m_tile, __shfl_xor_sync(FULL_MASK64, m_tile, 16));
      m_tile = fmaxf(m_tile, __shfl_xor_sync(FULL_MASK64, m_tile, 32));
      if (m_tile > m_prev) {
        float corr = fa_exp2(m_prev - m_tile);
        m_prev = m_tile;
        l_prev *= corr;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc_o[dt][j] *= corr;
      }
      float lsum = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        p[j] = (s[j] > -1.0e38f) ? fa_exp2(s[j] - m_prev) : 0.f;
        lsum += p[j];
      }
      l_prev += lsum;
    }

    /* The V group of this tile has to have landed.  The wait is outside the
     * "this warp has work" branch: the copy queue is per warp, so skipping a
     * wait would shift the reference point of every later wait. */
    __builtin_mxc_arrive_gvmcnt(WAIT_V);
    V7_BARRIER();

    if (tb < tile_hi) {
      /* ---- PV: D[dim][query] = sum_key V[key][dim] * P[query][key] ---- */
      const V2 pfrag = {pk2(fast_f2h(p[0]), fast_f2h(p[1])),
                        pk2(fast_f2h(p[2]), fast_f2h(p[3]))};
#pragma unroll
      for (int dt = 0; dt < DT; ++dt) {
        uint16_t yv[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) {
          const int row = 4 * q4 + v;
          const int dim = dt * 16 + cq;
          const int vswz = (dim / UNIT) ^ (row & (UPR - 1));
          yv[v] = cV[(size_t)row * D + (size_t)vswz * UNIT + (dim % UNIT)];
        }
        const V2 yf = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])};
        auto r = __builtin_mxc_mma_16x16x16f16(yf, pfrag,
                                                {acc_o[dt][0], acc_o[dt][1],
                                                 acc_o[dt][2], acc_o[dt][3]});
        acc_o[dt][0] = (float)r[0]; acc_o[dt][1] = (float)r[1];
        acc_o[dt][2] = (float)r[2]; acc_o[dt][3] = (float)r[3];
      }
    }

    /* ---- issue the copies of the tile after next ---- */
    {
      const int tb_next = tb + STAGES * NWARP;
      load_page_ids(block_table, bt_base, bt_stride, paged, page_size, ps_shift,
                    tb_next * KT, pgC, bC0, bC1);
      const bool valid = (tb_next < tile_hi);
      uint16_t *kdst = sK + (size_t)((it + STAGES) % STAGES * NWARP + warp) * KT * D;
      uint16_t *vdst = sV + (size_t)((it + STAGES) % STAGES * NWARP + warp) * KT * D;
      v7_copy_tile<D, KT, UNIT, UPR, ROWS_PER_INSTR, NINSTR>(
          kdst, kbase, tb_next * KT, seq_len, Hkv, page_size, ps_shift,
          pgC, bC0, bC1, two_page, paged, block_table, bt_base, lane, valid);
      v7_copy_tile<D, KT, UNIT, UPR, ROWS_PER_INSTR, NINSTR>(
          vdst, vbase, tb_next * KT, seq_len, Hkv, page_size, ps_shift,
          pgC, bC0, bC1, two_page, paged, block_table, bt_base, lane, valid);
    }
    pgA = pgB; bA0 = bB0; bA1 = bB1;
    pgB = pgC; bB0 = bC0; bB1 = bC1;
  }
#endif
  /* ---- drain the copies that are still in flight: the warp merge below
   * reuses the shared memory that they are writing into ---- */
  __builtin_mxc_arrive_gvmcnt(0);
  __syncthreads();

  /* ---- reconcile the four threads that share a query head ---- */
  float l_g = l_prev;
  float m_g = m_prev;
  m_g = fmaxf(m_prev, __shfl_xor_sync(FULL_MASK64, m_prev, 16));
  m_g = fmaxf(m_g, __shfl_xor_sync(FULL_MASK64, m_prev, 32));
  l_g = l_prev * fa_exp2(m_prev - m_g);
  l_g += __shfl_xor_sync(FULL_MASK64, l_g, 16);
  l_g += __shfl_xor_sync(FULL_MASK64, l_g, 32);

  float out_scale = 0.f;
  float *op = nullptr;
  float *lp = nullptr;
  if (num_splits > 1) {
    const size_t slot = ((size_t)sp * gridDim.x + bid) * gridDim.y + kvh;
    op = o_scratch + slot * GQ * D;
    lp = lse_scratch + slot * GQ * 4;
  }
  if constexpr (NWARP > 1) {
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
      l_all += lw * fa_exp2(mw - m_all);
    }
    float inv_l = (l_all > 0.f) ? (1.0f / l_all) : 0.f;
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
          float weight = fa_exp2(mw - m_all);
          float *src = ex + (w * 64 + lane) * DT * 4;
#pragma unroll
          for (int j = 0; j < 4; ++j) sum[j] += src[dt * 4 + j] * weight;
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
    float inv_l = (l_g > 0.f) ? (1.0f / l_g) : 0.f;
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
          for (int j = 0; j < 4; ++j) ov[j] = fast_f2h(acc_o[dt][j] * inv_l);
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
      l_all += l * fa_exp2(m - m_all);
    }
  } else {
    for (int sp = 0; sp < num_splits; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      float l = lp[slot * GQ * 4 + (size_t)q * 4 + 1];
      l_all += l * fa_exp2(m - m_all);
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
      acc += v * fa_exp2(m - m_all);
    }
  } else {
    for (int sp = 0; sp < num_splits; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      float v = op[(slot * GQ + (size_t)q) * D + d];
      acc += v * fa_exp2(m - m_all);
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
      l_all += l * fa_exp2(m - m_all);
    }
  } else {
    for (int sp = 0; sp < num_splits; ++sp) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      const float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
      const float l = lp[slot * GQ * 4 + (size_t)q * 4 + 1];
      l_all += l * fa_exp2(m - m_all);
    }
  }

  if (threadIdx.x == 0) {
    const float inv_l = (l_all > 0.f) ? (1.f / l_all) : 0.f;
    if constexpr (STATIC_SPLITS > 0) {
#pragma unroll
      for (int sp = 0; sp < STATIC_SPLITS; ++sp) {
        const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
        const float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
        weights[sp] = fa_exp2(m - m_all) * inv_l;
      }
    } else {
      for (int sp = 0; sp < num_splits; ++sp) {
        const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
        const float m = lp[slot * GQ * 4 + (size_t)q * 4 + 0];
        weights[sp] = fa_exp2(m - m_all) * inv_l;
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

/* v7: the shared memory the staging path needs.
 *
 * Two tiles per warp (K and V) per stage, without row padding, plus the Q
 * tile that every warp of the CTA reads. */
template <int D, int NWARP>
static constexpr int v7_smem_bytes() {
  return (MXFA_V7_STAGES * NWARP * 16 * D * 2 + 16 * D) * (int)sizeof(uint16_t);
}

template <int D, int GQ, int STAGE, int NWARP>
static void launch_mma_decode(const void *Q, const void *K, const void *V, void *O,
                              const void *block_table, const void *seqlens,
                              int B, int S, int Hq, int Hkv, int page_size,
                              int bt_stride, int split_id, int num_splits,
                              void *o_scratch, void *lse_scratch,
                              float scale, void *stream) {
  constexpr int DT = D / 16;
  constexpr int STAGING_SMEM = v7_smem_bytes<D, NWARP>();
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

/* ---- occupancy probe -----------------------------------------------------
 * The compiler's -resource-usage report states registers and staticMaxWarps,
 * but only the runtime occupancy API reflects the real register file, the
 * 64 KiB shared-memory budget per PEU and the per-PEU thread cap.  This probe
 * reports the ground truth for the decode kernel so that the shared-memory
 * footprint and the register pressure can be separated.
 *
 * out[0] = resident CTAs per PEU, out[1] = threads per CTA,
 * out[2] = dynamic shared bytes, out[3] = runtime error code.
 */
template <int D, int GQ, int STAGE, int NWARP>
static int v4_occupancy_one(int *out) {
  constexpr int DT = D / 16;
  constexpr int STAGING_SMEM = v7_smem_bytes<D, NWARP>();
  constexpr int REDUCTION_SMEM =
      NWARP > 1 ? (64 * NWARP * DT * 4 + NWARP * 16 * 2) * (int)sizeof(float) : 0;
  constexpr int SMEM =
      STAGING_SMEM > REDUCTION_SMEM ? STAGING_SMEM : REDUCTION_SMEM;
  int nb = 0;
  mcError_t e = mcOccupancyMaxActiveBlocksPerMultiprocessor(
      &nb, (const void *)mma_decode_kernel<D, GQ, STAGE, NWARP>, 64 * NWARP, SMEM);
  out[0] = nb;
  out[1] = 64 * NWARP;
  out[2] = SMEM;
  out[3] = (int)e;
  return 0;
}

extern "C" int mxfa_v4_occupancy(int nwarp, int stage, int *out) {
  out[0] = -1;
  out[1] = 0;
  out[2] = 0;
  out[3] = -1;
  if (stage != 5) return -1;
  switch (nwarp) {
    case 1: return v4_occupancy_one<128, 8, 5, 1>(out);
    case 2: return v4_occupancy_one<128, 8, 5, 2>(out);
    case 3: return v4_occupancy_one<128, 8, 5, 3>(out);
    case 4: return v4_occupancy_one<128, 8, 5, 4>(out);
    case 6: return v4_occupancy_one<128, 8, 5, 6>(out);
    case 8: return v4_occupancy_one<128, 8, 5, 8>(out);
    default: return -1;
  }
}
