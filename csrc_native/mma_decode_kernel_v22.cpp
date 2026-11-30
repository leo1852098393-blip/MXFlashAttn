/**
 * mma_decode_kernel_v4.cpp — tensor-core (MACA 16x16x16) decode prototype, v4.
 *
 * v4 changes two things against the v2b kernel (16-byte staging loads, no
 * page-table prefetch), and both of them attack the same thing: the exposed
 * HBM latency of the staging step.
 *
 * 1. Scalar page-table handling.
 *    The frozen v1 kernel resolved the page id of every staged element with
 *    its own dependent `block_table[]` load and its own integer division by
 *    the page size.  v2 hoisted the lookup out of the loop but kept the page
 *    values in a small array that it indexed with a runtime value, so the
 *    compiler had to put the array in local memory; that measured 0.882x /
 *    0.891x on its own.
 *    v4 keeps the page ids in two scalar registers per tile.  A tile of
 *    KT=16 keys touches at most two pages when the page size is at least KT,
 *    and the page index of a key inside the tile is then a compare
 *    (`rem + row >= page_size`), not a division.  When the page size is
 *    smaller than the tile the kernel falls back to the exact per-element
 *    lookup of v1, so the numerical contract does not depend on the page
 *    size.
 *
 * 2. A register-level software pipeline.
 *    v2b staged a tile and immediately consumed it, so the global load
 *    latency of every tile was exposed: the warp waited for the loads before
 *    it could start the MMA.  v4 issues the loads of the *next* tile before
 *    the MMA of the current tile and publishes them into the shared buffer
 *    afterwards.  The shared-memory footprint stays at the single-buffer size
 *    (the double-buffer build had to be rejected because it halves the CTA
 *    count per AP on C500's 64 KiB budget), and the register cost stays the
 *    same as v2b because the staging registers are reused.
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

/* The swizzled column of an element, see MXFA_SWIZZLE above. */
__device__ __forceinline__ int mxfa_swz(int row, int col) {
#if MXFA_SWIZZLE
  return col ^ (8 * (row & 15));
#else
  return col;
#endif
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

/* v16: the swizzled 128-column shared layout.
 *
 * The champion keeps 7 CTAs per PEU because its shared staging tiles take
 * 9216 bytes of the 64 KiB budget.  A tile of 16 keys and 128 dimensions
 * needs 4096 bytes, so 8 CTAs would fit in 8192 bytes - but only if the row
 * stride is exactly the head dimension, and a stride of 128 puts every one
 * of the sixteen rows of the K fragment read on the same bank: measured,
 * that build is 23.8 % slower than the champion.
 *
 * MXFA_SWIZZLE removes the padding requirement by permuting the column
 * inside the row: the element (row, col) is stored at column
 * `col ^ (8 * (row & 15))`.  The permutation only touches the bits above the
 * two that a four-half group needs, so the 16-byte staging stores, the
 * 8-byte K fragment reads and the 2-byte V fragment reads all stay aligned,
 * and the sixteen rows of the K fragment read land on sixteen different
 * banks instead of one.
 */
#ifndef MXFA_SWIZZLE
#define MXFA_SWIZZLE 0
#endif
#if MXFA_SWIZZLE
#define MXFA_EFF_STRIDE(D) (D)
#else
#define MXFA_EFF_STRIDE(D) ((D) + MXFA_STRIDE_PAD)
#endif

/* v16: shared-memory throttle (research only).
 *
 * MXFA_SMEM_PAD_BYTES adds unused dynamic shared memory to the launch, which
 * lowers the number of resident CTAs per PEU without touching a single line of
 * the algorithm: the addresses, the staging, the fragments, the MMA and the
 * numerical order are exactly the ones of the champion, so the output stays
 * bit for bit the champion's output.  It exists to measure the slope of the
 * occupancy curve: if fewer resident warps do not cost bandwidth, then the
 * shared-memory footprint is not what limits the kernel and the routes that
 * would shrink it (a register-level transpose of V, which would take the V
 * tile out of shared memory) cannot pay for themselves either.
 */
#ifndef MXFA_SMEM_PAD_BYTES
#define MXFA_SMEM_PAD_BYTES 0
#endif

/* v16: the three diagnostic probes of the fragment and MMA budget.
 *
 *   MXFA_VFRAG_WIDE_PROBE  the V fragment is read with one 8-byte load per
 *                          dim tile instead of four 2-byte loads.  The values
 *                          are wrong on purpose; the probe is the ceiling of
 *                          every route that widens the V fragment read.
 *   MXFA_NO_QK_MMA         the QK product becomes a constant.  The K fragment
 *                          read stays alive, so the probe measures the QK MMA.
 *   MXFA_NO_PV_MMA         the PV product becomes a constant.  The V fragment
 *                          read stays alive, so the probe measures the PV MMA.
 *
 * None of the three is an attention output; they exist to locate the last
 * 9.7 % of the champion against the arithmetic-free bound of section 4.1.
 */
#ifndef MXFA_VFRAG_WIDE_PROBE
#define MXFA_VFRAG_WIDE_PROBE 0
#endif
#ifndef MXFA_NO_QK_MMA
#define MXFA_NO_QK_MMA 0
#endif
#ifndef MXFA_NO_PV_MMA
#define MXFA_NO_PV_MMA 0
#endif

/* v8 switches (both default to 1, both default to the v4 behaviour when 0):
 *
 *   MXFA_V8_QK_INDEP  1 = one accumulator per dim tile for the QK product,
 *                         so the eight MMAs over the head dimension do not
 *                         form a serial chain;
 *   MXFA_V8_FRAG_HOIST 1 = every K and V fragment is read before the first
 *                         MMA of its group, so the shared-memory latency
 *                         overlaps the arithmetic.
 */
#ifndef MXFA_V8_QK_INDEP
#define MXFA_V8_QK_INDEP 1
#endif

#ifndef MXFA_V8_FRAG_HOIST
#define MXFA_V8_FRAG_HOIST 1
#endif

/* v9 switches (both default to 1):
 *
 *   MXFA_V9_QREG       1 = the Q fragments are read straight from global
 *                         memory into registers and the shared Q tile is
 *                         not allocated at all;
 *   MXFA_V9_WIDE_KFRAG 1 = the K fragment is read with one 8-byte load per
 *                         dim tile instead of four 2-byte loads.
 *
 * The Q tile was pure overhead.  The vendor's decode CTA (MetaX FA2,
 * traits <128,16,16,1>) reserves 8192 bytes of shared memory - exactly the
 * K and V tiles - and keeps Q in registers; our CTA reserved 32256 bytes for
 * the same two tiles plus a Q tile that nothing but the fragment load needed.
 */
#ifndef MXFA_V9_QREG
#define MXFA_V9_QREG 1
#endif

#ifndef MXFA_V9_WIDE_KFRAG
#define MXFA_V9_WIDE_KFRAG 1
#endif

/* MXFA_V9_ALT_BUF 1 = alternate between two shared staging buffers per warp.
 *
 * With one buffer per warp the publish of tile n+1 has to wait for the MMA of
 * tile n to finish reading the same buffer, so the arithmetic and the memory
 * movement are serialised instead of overlapped - and the time budget shows
 * exactly that: removing the QK MMAs and the PV MMAs separately saves more
 * together than removing both at once.
 *
 * Two buffers per warp let the publish of tile n+1 run into the other buffer
 * while the MMA of tile n still reads the first one.  It costs shared memory,
 * and the occupancy probe says occupancy is not what limits this kernel.
 */
#ifndef MXFA_V9_ALT_BUF
#define MXFA_V9_ALT_BUF 0
#endif

/* v10: read the Q fragment of a dim tile from global memory inside the tile
 * loop instead of keeping all eight fragments alive for the whole sequence.
 *
 * The staged-path probe showed that the decode kernel's arithmetic is not the
 * limit: the same pipeline without the arithmetic runs at 1503 GB/s.  What the
 * probe also showed is that the register count matters - the probe variant
 * that keeps two fragment arrays alive drops from 1510 to 1367 GB/s.  The
 * decode kernel keeps the Q fragments (16 registers), the eight K fragments
 * (16), the eight V fragments (16), the two QK accumulators (32) and the
 * output accumulator (32) alive at the same time, and that is what limits the
 * number of resident warps.
 *
 * The Q tile is tiny (B * GQ * D halves) and stays in L2, so re-reading one
 * 8-byte fragment per dim tile per tile is cheap; it trades eight live
 * registers for eight L2 loads that the compiler can hoist out of the tile
 * loop if it wants to. */
#ifndef MXFA_V10_QFRAG_LATE
#define MXFA_V10_QFRAG_LATE 0
#endif

/* v10: branch-free staging.
 *
 * The staged-path probe reaches 1503 GB/s with the same addressing, the same
 * shared layout and the same pipeline as the decode kernel, so the difference
 * between the two is in the staging code itself.  The frozen staging path
 * guards every element with `key < seq_len` and writes an `init` value into
 * the staging registers first, which turns the eight loads of a tile into
 * predicated loads behind a branch.
 *
 * The branch-free form clamps the key to the last valid key instead.  The
 * out-of-range keys of the last tile are masked out by the softmax and their
 * probability is zero, so the value that is loaded cannot change the result.
 * The paged form addresses the cache with the two page ids of the key tile,
 * so a tile never crosses more than two pages: the path needs a page size of
 * at least KT = 16 keys, and the binding rejects smaller pages. */
#ifndef MXFA_V10_NOPRED
#define MXFA_V10_NOPRED 0
#endif

/* v13: diagnostic - replace the K fragment read with a constant.
 *
 * MXFA_VFRAG_REG already removes the V fragment read this way.  The K
 * fragment is read with one 8-byte load per dim tile, the V fragment with
 * four 2-byte loads per dim tile, so the two have to be separable to know
 * what a transposed V layout would be worth.  The build is a diagnostic:
 * the result is not an attention output.
 */
#ifndef MXFA_KFRAG_REG
#define MXFA_KFRAG_REG 0
#endif

/* v12: read the V fragments before the QK products.
 *
 * The V fragments are the input of the PV products and they do not depend on
 * the softmax, but the frozen code reads them after the softmax, so their
 * shared-memory latency sits on the critical path between the QK products and
 * the PV products.  Reading them at the top of the tile lets the loads
 * overlap the QK products and the softmax.  It costs the sixteen registers
 * that hold the fragments, so it is a measurement, not an assumption. */
#ifndef MXFA_V12_VFRAG_EARLY
#define MXFA_V12_VFRAG_EARLY 0
#endif

#if MXFA_V9_QREG && defined(MXFA_QFRAG_SMEM)
#error "MXFA_V9_QREG keeps the Q fragments in registers"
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

/* Clamp a page id to the KV cache.
 *
 * A CUDA graph capture runs the kernel once with the dummy metadata of the
 * capture, and that dummy block table can hold page ids that are outside the
 * cache.  Reading them is an illegal address that takes the whole engine
 * down, not a wrong number.  The page id is therefore clamped to the cache:
 * the row that reads a clamped page produces a meaningless value, and a
 * capture only records the launch - the replay reads the real block table.
 */
#if MXFA_CLAMP_PAGE
static __device__ __forceinline__ int clamp_page_id(int blk, int max_pages) {
  /* Branchless on purpose: a branch here would break the software pipeline
   * that issues the page id loads of the next tiles early, and the kernel is
   * memory bound. */
  const int hi = (max_pages > 0) ? (max_pages - 1) : 0x7fffffff;
  const int b = (blk < 0) ? 0 : blk;
  return (b > hi) ? hi : b;
}
#else
static __device__ __forceinline__ int clamp_page_id(int blk, int max_pages) {
  (void)max_pages;
  return blk;
}
#endif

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
    const int *__restrict__ block_table, int bt_base, int page_bound, bool paged,
    int page_size, int max_pages, int ps_shift, int k0, int &p_lo, int &blk0, int &blk1) {
  /* v20: the bound is the number of pages of the sequence, and not the
   * stride of the row.  The pages of a request are the first pages of its
   * row, so a page id read inside this bound is a page this request owns and
   * the address it produces is inside the cache by construction.  The v16
   * kernel bounds the index with the stride of the row, so a split that
   * starts past the end of the sequence reads a page id of a request that is
   * gone, or of no pool at all, and the read faults.  The value of the page
   * id is not touched, so this bound costs no dependency on the load. */
  p_lo = (ps_shift >= 0) ? (k0 >> ps_shift) : (k0 / page_size);
  blk0 = 0;
  blk1 = 0;
  if (!paged) return;
  if (p_lo >= 0 && p_lo < page_bound)
    blk0 = clamp_page_id(block_table[bt_base + p_lo], max_pages);
  if (p_lo + 1 >= 0 && p_lo + 1 < page_bound)
    blk1 = clamp_page_id(block_table[bt_base + p_lo + 1], max_pages);
}

/* v4: stage one key tile into the register file.
 *
 * `rem` is the offset of the tile's first key inside its page, `blk0`/`blk1`
 * are the page ids of the tile.  `two_page` says that the page size is at
 * least the tile size, so two page ids are enough; otherwise the exact
 * per-element lookup of the frozen kernel is used.
 */
template <typename LD, int D, int KT, int VPR, int VPT, int NLD>
static __device__ __forceinline__ void load_kv_tile(
    const uint16_t *__restrict__ kbase, const uint16_t *__restrict__ vbase,
    const int *__restrict__ block_table, int bt_base, int page_bound, bool paged,
    int page_size, int ps_shift, int seq_len, int Hkv, int k0, int rem,
    int blk0, int blk1, bool two_page, int lane, LD init, LD *kreg, LD *vreg) {
#pragma unroll
  for (int j = 0; j < NLD; ++j) {
    const int i = lane + j * 64;
    const int row = i / VPT;
    const int col = (i - row * VPT) * VPR;
    const int key = k0 + row;
#if MXFA_V10_NOPRED
    /* branch-free staging: clamp the key to the last valid key instead of
     * predicating the load.  The out-of-range keys of the last tile are
     * masked out by the softmax and their probability is zero, so the value
     * that is loaded cannot change the result.  The paged form uses the two
     * page ids of the tile, which covers tiles of 16 keys for pages of at
     * least 16 keys; the binding rejects smaller pages. */
    {
      size_t off;
      if (!paged) {
        const int keyc = (key < seq_len) ? key : (seq_len - 1);
        off = (size_t)keyc * Hkv * D + (size_t)col;
      } else {
        int slot = rem + row;
        int blk = blk0;
        if (slot >= page_size) {
          slot -= page_size;
          blk = blk1;
        }
        off = ((size_t)blk * page_size + slot) * Hkv * D + (size_t)col;
      }
      kreg[j] = *(const LD *)(kbase + off);
      vreg[j] = *(const LD *)(vbase + off);
    }
#else
    kreg[j] = init;
    vreg[j] = init;
    if (key < seq_len) {
      size_t off;
      if (!paged) {
        off = (size_t)key * Hkv * D + (size_t)col;
      } else if (two_page) {
        int slot = rem + row;
        int blk = blk0;
        if (slot >= page_size) {
          slot -= page_size;
          blk = blk1;
        }
        off = ((size_t)blk * page_size + slot) * Hkv * D + (size_t)col;
      } else {
        const int pg = (ps_shift >= 0) ? ((k0 + row) >> ps_shift)
                                       : ((k0 + row) / page_size);
        const int blk = (pg >= 0 && pg < page_bound) ? block_table[bt_base + pg] : 0;
        const int slot = (k0 + row) - pg * page_size;
        off = ((size_t)blk * page_size + slot) * Hkv * D + (size_t)col;
      }
      kreg[j] = *(const LD *)(kbase + off);
      vreg[j] = *(const LD *)(vbase + off);
    }
#endif
  }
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
    *(V2U *)(base + (size_t)row * stride + mxfa_swz(row, col)) = value;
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
    *(V4U *)(base + (size_t)row * stride + mxfa_swz(row, col)) = value;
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
  constexpr int STRIDE = MXFA_EFF_STRIDE(D);
  constexpr int V_STRIDE = MXFA_V_TRANSPOSE ? (KT + 16) : STRIDE;
  constexpr int V_ROWS = MXFA_V_TRANSPOSE ? D : KT;
  constexpr int BUFFER_COUNT = MXFA_SINGLE_BUFFER ? 1 : 2;
#if MXFA_V9_ALT_BUF
  /* The alternating buffers are addressed as warp * BUFFER_COUNT + (it & 1),
   * so the staging area needs two buffers per warp.  With a single buffer per
   * warp the index runs past the allocation and the kernel writes outside the
   * shared-memory window. */
  static_assert(BUFFER_COUNT >= 2,
                "MXFA_V9_ALT_BUF needs two shared staging buffers per warp");
#endif
  constexpr int VPR = MXFA_V2_LDHALVES;    /* halves per staging load             */
  constexpr int VPT = D / VPR;             /* load chunks per key row            */
  constexpr int NLD = KT * VPT / 64;       /* loads per thread per tile           */
  static_assert(STRIDE >= D, "shared-memory stride cannot truncate a row");
  static_assert(
      STRIDE % VPR == 0,
      "shared-memory rows must preserve the staging vector alignment");
#if MXFA_SWIZZLE
  static_assert(MXFA_V9_QREG,
                "MXFA_SWIZZLE needs the Q fragments in registers: the shared Q "
                "tile would have to be swizzled as well");
  static_assert(!MXFA_V_TRANSPOSE,
                "MXFA_SWIZZLE and MXFA_V_TRANSPOSE are different shared layouts");
  static_assert(STRIDE == D,
                "the swizzled layout only exists for the unpadded stride");
#endif
#if MXFA_V2_LOAD16
  static_assert(D % 8 == 0, "16-byte staging needs a head_dim multiple of 8");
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
  uint16_t *sK = smem;                                  /* [BUFFER_COUNT*NWARP][KT][STRIDE] */
  uint16_t *sV = sK + BUFFER_COUNT * NWARP * KT * STRIDE;
  uint16_t *sQ = MXFA_Q_IN_K_BUFFER
      ? sK
      : sV + BUFFER_COUNT * NWARP * V_ROWS * V_STRIDE;

  /* ---- load Q (once, shared by every warp) ---- */
#if !MXFA_V9_QREG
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
#endif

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
#if MXFA_V9_QREG
  /* v9: straight from global memory.
   *
   * Every thread needs exactly one Q fragment per dim tile: four halves of
   * one query row.  That is one 8-byte load, so the shared Q tile - 16 rows
   * of head_dim - was never needed in the first place.  Only the query slots
   * that exist may be read: with GQ < 16 the slots cq >= GQ belong to the
   * next kv head, and the MMA has to see zeros there.
   *
   * v10 (MXFA_V10_QFRAG_LATE): the fragment of a dim tile is read inside the
   * tile loop instead of being kept alive for the whole sequence.
   */
  const bool qvalid = (cq < GQ);
  const int qrow = qvalid ? cq : 0;
  const uint16_t *qsrc = Q + (size_t)bid * Hq * D + (size_t)(qbase + qrow) * D;
#if !MXFA_V10_QFRAG_LATE
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    uint64_t w = *(const uint64_t *)(qsrc + dt * 16 + 4 * q4);
    if (!qvalid) w = 0;
    qfrag[dt] = {(uint32_t)w, (uint32_t)(w >> 32)};
  }
#endif
#else
#ifndef MXFA_QFRAG_SMEM
#pragma unroll
  for (int dt = 0; dt < DT; ++dt) {
    uint16_t yv[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) yv[v] = sQ[cq * STRIDE + dt * 16 + 4 * q4 + v];
    qfrag[dt] = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])};
  }
#endif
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
#if MXFA_V12_VFRAG_EARLY
  /* the V fragments are read before the QK products: they do not depend on
   * the softmax, so their shared-memory latency can overlap the QK products
   * and the softmax instead of sitting on the critical path */
  V2 yfrag_early[(MXFA_PV_TILES > 0) ? MXFA_PV_TILES : 1];
#endif

  /* ---- per warp staging registers ---- */
  MXFA_V2_LDTYPE kreg[NLD], vreg[NLD];
#if MXFA_V4_PREFETCH_DEPTH >= 2
  /* second staging set: holds the tile one step further ahead, so that two
   * tiles are in flight at the same time (see MXFA_V4_PREFETCH_DEPTH). */
  MXFA_V2_LDTYPE kreg_b[NLD], vreg_b[NLD];
#endif
#if MXFA_STRIP_COMPUTE
  uint32_t strip_checksum =
      0x9e3779b9u ^ (uint32_t)tid ^ ((uint32_t)bid << 8)
      ^ ((uint32_t)kvh << 16) ^ ((uint32_t)sp << 24);
#endif

  /*
   * v4: page-table handling.
   *
   * The paged KV layout addresses a key through the per-sequence block table,
   * so the address of a KV element depends on a value that lives in memory.
   * The frozen kernel resolved that value inside the staging loop, so each
   * staged element waited for a full memory round trip before its K/V load
   * could even be addressed.
   *
   * v4 keeps the page ids of a tile in two scalar registers.  A tile of KT
   * keys touches at most two pages when the page size is at least KT, and
   * the page index of a key inside the tile is then a compare rather than a
   * division.  See load_page_ids() and load_kv_tile() above.
   */
  const int ps_shift = (page_size > 0 && (page_size & (page_size - 1)) == 0)
                           ? (__ffs(page_size) - 1)
                           : -1;
  const int bt_base = (int)((size_t)bid * bt_stride);
  /* v20: the number of pages this sequence owns, and the bound of the index
   * of a page id.  The pages of a request are the first pages of its row, so
   * a page id read inside this bound is a page this request owns.  A split
   * that starts past the end of the sequence reads no page id at all, and
   * its address falls inside the cache: the v16 kernel read the page id of
   * the row there, which is a page of a request that is gone. */
  const int seq_pages = (page_size > 0 && seq_len > 0)
                            ? ((ps_shift >= 0)
                                   ? ((seq_len + page_size - 1) >> ps_shift)
                                   : ((seq_len + page_size - 1) / page_size))
                            : 0;
  const int page_bound = (seq_pages < bt_stride) ? seq_pages : bt_stride;
  /* The number of pages the KV cache holds.  In the paged form S is the size
   * of the cache in keys (the number of pages times the page size), so the
   * bound is exact; a row whose page id is outside it is clamped instead of
   * read.  The non paged form uses S as the stride of one sequence. */
  const int max_pages = (S > 0 && page_size > 0)
                            ? ((S + page_size - 1) / page_size)
                            : 0;
  /* two page ids cover a tile whenever a page holds at least KT keys */
  const bool two_page = MXFA_V4_SCALAR_PAGE ? (page_size >= KT)
                                : false;
  /* the strip diagnostic replaces the MMA work instead of running next to it */
  constexpr bool kStripOnly = (MXFA_STRIP_COMPUTE != 0);

  /* page ids of the tile that is loaded next, and of the tile after it */
  int p_cur = 0, blk_cur0 = 0, blk_cur1 = 0;
  int p_nxt = 0, blk_nxt0 = 0, blk_nxt1 = 0;

  /* ---- v4 prologue -------------------------------------------------------
   *
   * The first tile of this warp is staged and published before the loop.  From
   * then on the loop keeps three things in flight at the same time: the loads
   * of the next tile (registers), the tile that is being computed (shared
   * memory) and the page ids of the tile after that (registers).  The shared
   * memory footprint stays at the single-buffer size, because the double-buffer
   * build had to be rejected: it doubles the staging footprint and C500 only
   * offers 64 KiB of shared memory per AP.
   */
  {
    const int tb0 = tile_lo + warp;
    const int k0_0 = tb0 * KT;
    load_page_ids(block_table, bt_base, page_bound, paged, page_size, max_pages, ps_shift,
                  k0_0, p_cur, blk_cur0, blk_cur1);
    const int rem_0 = k0_0 - p_cur * page_size;
    MXFA_V2_LDTYPE init0 = MXFA_V2_LDINIT;
    load_kv_tile<MXFA_V2_LDTYPE, D, KT, VPR, VPT, NLD>(
        kbase, vbase, block_table, bt_base, page_bound, paged, page_size,
        ps_shift, seq_len, Hkv, k0_0, rem_0, blk_cur0, blk_cur1, two_page, lane,
        init0, kreg, vreg);
#if MXFA_V4_REGPREFETCH
    /* the page ids of the tile that is prefetched first */
    load_page_ids(block_table, bt_base, page_bound, paged, page_size, max_pages, ps_shift,
                  (tb0 + NWARP) * KT, p_cur, blk_cur0, blk_cur1);
    /* and of the tile after that */
    load_page_ids(block_table, bt_base, page_bound, paged, page_size, max_pages, ps_shift,
                  (tb0 + 2 * NWARP) * KT, p_nxt, blk_nxt0, blk_nxt1);

    if constexpr (STAGE >= 2) {
      /* The prologue publishes the first tile into the buffer that the first
       * iteration reads, which is buffer (0 & 1) = 0 of this warp. */
      const int pub0 = MXFA_V9_ALT_BUF ? (warp * BUFFER_COUNT) : warp;
      uint16_t *pK = sK + pub0 * KT * STRIDE;
      uint16_t *pV = sV + pub0 * V_ROWS * V_STRIDE;
#pragma unroll
      for (int j = 0; j < NLD; ++j) {
        const int i = lane + j * 64;
        const int row = i / VPT;
        const int col = (i - row * VPT) * VPR;
#if MXFA_V2_LOAD16
        *(V4U *)(pK + row * STRIDE + mxfa_swz(row, col)) = kreg[j];
        store_v_fragment16<MXFA_V_TRANSPOSE>(pV, row, col, V_STRIDE, vreg[j]);
#else
        *(V2U *)(pK + row * STRIDE + mxfa_swz(row, col)) = kreg[j];
        store_v_fragment<MXFA_V_TRANSPOSE>(pV, row, col, V_STRIDE, vreg[j]);
#endif
      }
#ifdef MXFA_WARP_BARRIER
      __syncwarp();
#else
      __syncthreads();
#endif
    }
#if MXFA_V4_PREFETCH_DEPTH >= 2
    /* depth 2: stage the tile after next as well, so that from the first
     * iteration on two tiles are in flight.  The page ids of that tile are
     * already in p_cur/blk_cur0/blk_cur1 (loaded above). */
    if ((tb0 + NWARP) < tile_hi) {
      const int k0b = (tb0 + NWARP) * KT;
      const int remb = k0b - p_cur * page_size;
      MXFA_V2_LDTYPE initb = MXFA_V2_LDINIT;
      load_kv_tile<MXFA_V2_LDTYPE, D, KT, VPR, VPT, NLD>(
          kbase, vbase, block_table, bt_base, page_bound, paged, page_size,
          ps_shift, seq_len, Hkv, k0b, remb, blk_cur0, blk_cur1, two_page, lane,
          initb, kreg_b, vreg_b);
      asm volatile("" ::: "memory");
    }
#endif
#else
    /* Without the pipeline the loop stages and publishes the tile itself, so
     * the prologue only has to prime the page ids. */
    load_page_ids(block_table, bt_base, page_bound, paged, page_size, max_pages, ps_shift,
                  (tb0 + NWARP) * KT, p_nxt, blk_nxt0, blk_nxt1);
#endif
  }

  for (int it = 0; it < ngroups; ++it) {
    const int tb = tile_lo + it * NWARP + warp;  /* this warp's tile          */
    /* The tile this iteration computes lives in buffer (it & 1) when the
     * buffers alternate; the tile published at the end of this iteration goes
     * into the other one. */
    const int cur = MXFA_V9_ALT_BUF ? (warp * BUFFER_COUNT + (it & 1)) : warp;
    uint16_t *cK = sK + cur * KT * STRIDE;
    uint16_t *cV = sV + cur * V_ROWS * V_STRIDE;
    const int tb_next = tb + NWARP;
    const bool has_next = (tb_next < tile_hi);

#if MXFA_V4_REGPREFETCH
    if constexpr (STAGE >= 2) {
#if MXFA_V4_PREFETCH_DEPTH >= 2
      /* depth 2: the tile two steps ahead is issued into the staging set that
       * was published two iterations ago.  The tile one step ahead - the one
       * this iteration publishes into shared memory - was staged earlier, so
       * two tiles are in flight at any time.  The page ids of the far tile
       * are in p_nxt at this point (the prologue primes them for the first
       * iteration and every iteration rotates them). */
      const int tb_far = tb + 2 * NWARP;
      const bool has_far = (tb_far < tile_hi);
      if (has_far) {
        const int k0f = tb_far * KT;
        const int remf = k0f - p_nxt * page_size;
        MXFA_V2_LDTYPE initf = MXFA_V2_LDINIT;
        if (it & 1) {
          load_kv_tile<MXFA_V2_LDTYPE, D, KT, VPR, VPT, NLD>(
              kbase, vbase, block_table, bt_base, page_bound, paged, page_size,
              ps_shift, seq_len, Hkv, k0f, remf, blk_nxt0, blk_nxt1, two_page,
              lane, initf, kreg_b, vreg_b);
        } else {
          load_kv_tile<MXFA_V2_LDTYPE, D, KT, VPR, VPT, NLD>(
              kbase, vbase, block_table, bt_base, page_bound, paged, page_size,
              ps_shift, seq_len, Hkv, k0f, remf, blk_nxt0, blk_nxt1, two_page,
              lane, initf, kreg, vreg);
        }
        /* keep the compiler from sinking the loads into the shared-memory
         * store at the end of the iteration */
        asm volatile("" ::: "memory");
      }
      /* the page ids of the tile three steps ahead */
      if (has_far && (tb_far + NWARP) < tile_hi) {
        load_page_ids(block_table, bt_base, page_bound, paged, page_size, max_pages,
                      ps_shift, (tb_far + NWARP) * KT, p_nxt, blk_nxt0,
                      blk_nxt1);
      }
#else
      if (has_next) {
        /* v4: issue the loads of the NEXT tile before the MMA of this one.
         * The results stay in the staging registers until the tile is
         * published into the shared buffer at the end of the iteration, so the
         * HBM latency of a tile overlaps with the arithmetic of the previous
         * one.  The page ids of the tile are already in registers. */
        const int k0n = tb_next * KT;
        const int remn = k0n - p_cur * page_size;
        MXFA_V2_LDTYPE init1 = MXFA_V2_LDINIT;
        load_kv_tile<MXFA_V2_LDTYPE, D, KT, VPR, VPT, NLD>(
            kbase, vbase, block_table, bt_base, page_bound, paged, page_size,
            ps_shift, seq_len, Hkv, k0n, remn, blk_cur0, blk_cur1, two_page,
            lane, init1, kreg, vreg);
        /* Keep the compiler from sinking the loads into the shared-memory
         * store at the end of the iteration: the whole point of the pipeline
         * is that they are in flight while the MMA runs. */
        asm volatile("" ::: "memory");
      }
      /* the page ids of the tile after the next one */
      if (has_next && (tb_next + NWARP) < tile_hi) {
        load_page_ids(block_table, bt_base, page_bound, paged, page_size, max_pages,
                      ps_shift, (tb_next + NWARP) * KT, p_nxt, blk_nxt0,
                      blk_nxt1);
      }
#endif
    }
#else
    if constexpr (STAGE >= 2) {
      if (tb < tile_hi) {
        /* Ablation: no pipeline.  The tile is staged and published before the
         * MMA of the same tile runs, which is the v2b behaviour. */
        const int k0c = tb * KT;
        const int remc = k0c - p_cur * page_size;
        MXFA_V2_LDTYPE init2 = MXFA_V2_LDINIT;
        load_kv_tile<MXFA_V2_LDTYPE, D, KT, VPR, VPT, NLD>(
            kbase, vbase, block_table, bt_base, page_bound, paged, page_size,
            ps_shift, seq_len, Hkv, k0c, remc, blk_cur0, blk_cur1, two_page,
            lane, init2, kreg, vreg);
#pragma unroll
        for (int j = 0; j < NLD; ++j) {
          const int i = lane + j * 64;
          const int row = i / VPT;
          const int col = (i - row * VPT) * VPR;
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
#ifdef MXFA_WARP_BARRIER
        __syncwarp();
#else
        __syncthreads();
#endif
      }
      /* the page ids of the next tile */
      if (tb_next < tile_hi) {
        load_page_ids(block_table, bt_base, page_bound, paged, page_size, max_pages,
                      ps_shift, tb_next * KT, p_nxt, blk_nxt0, blk_nxt1);
      }
    }
#endif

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
                  cK + (size_t)row * STRIDE + mxfa_swz(row, col));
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
                    cV + (size_t)row * V_STRIDE + mxfa_swz(row, col));
            v_word0 = v_words[0];
            v_word1 = v_words[1];
          }
          strip_checksum ^=
              k_words[0] ^ k_words[1] ^ v_word0 ^ v_word1
              ^ (0x7f4a7c15u + (uint32_t)j);
        }
      }
#endif

    const int k0 = tb * KT;
#if MXFA_V12_VFRAG_EARLY
    {
#pragma unroll
      for (int dt = 0; dt < MXFA_PV_TILES; ++dt) {
        if constexpr (MXFA_V_TRANSPOSE) {
          yfrag_early[dt] = *(const V2 *)(cV
              + (size_t)(dt * 16 + cq) * V_STRIDE + 4 * q4);
        } else {
#if MXFA_VFRAG_WIDE_PROBE
          /* Diagnostic: the V fragment read as one 8-byte load per dim tile
           * instead of four 2-byte loads.  The values are wrong on purpose -
           * the probe only measures what the narrow fragment reads cost, and
           * it is the ceiling of every route that widens them. */
          yfrag_early[dt] = *(const V2 *)(cV + (size_t)(4 * q4) * STRIDE +
                                          dt * 16 + (cq & ~3));
#else
          uint16_t yv[4];
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            yv[v] = cV[(4 * q4 + v) * STRIDE +
                        mxfa_swz(4 * q4 + v, dt * 16 + cq)];
          }
          yfrag_early[dt] = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])};
#endif
        }
      }
    }
#endif
    if (tb < tile_hi && !kStripOnly) {

    /* ---- QK: D[key][query] = sum_d K[key][d] * Q[query][d] ----
     *
     * v8 changes two things over v4, both switchable:
     *
     *  * MXFA_V8_QK_INDEP: one accumulator per dim tile instead of a single
     *    serial chain.  The eight products over the head dimension are
     *    independent, so the chained form made every MMA wait for the result
     *    of the previous one.  v8 sums the eight partial results once at the
     *    end - the pattern mctlass uses everywhere (`accum[m][n]`).
     *  * MXFA_V8_FRAG_HOIST: every K fragment is read before the first MMA
     *    runs, so the shared-memory latency overlaps the arithmetic instead
     *    of preceding every single MMA.
     */
    constexpr int QKT = (MXFA_QK_TILES > 0) ? MXFA_QK_TILES : 1;
    float acc_s[4] = {0.f, 0.f, 0.f, 0.f};
#if MXFA_V8_QK_INDEP
    float qk[QKT][4];
#pragma unroll
    for (int t = 0; t < QKT; ++t)
#pragma unroll
      for (int j = 0; j < 4; ++j) qk[t][j] = 0.f;
    V2 xfrag[QKT];
#pragma unroll
    for (int dt = 0; dt < MXFA_QK_TILES; ++dt) {
#if MXFA_V9_WIDE_KFRAG
      /* one 8-byte load per dim tile instead of four 2-byte loads */
      const uint64_t xw =
          *(const uint64_t *)(cK + cq * STRIDE + mxfa_swz(cq, dt * 16 + 4 * q4));
      xfrag[dt] = {(uint32_t)xw, (uint32_t)(xw >> 32)};
#else
      uint16_t xv[4];
#pragma unroll
      for (int v = 0; v < 4; ++v)
        xv[v] = cK[cq * STRIDE + mxfa_swz(cq, dt * 16 + 4 * q4) + v];
      xfrag[dt] = {pk2(xv[0], xv[1]), pk2(xv[2], xv[3])};
#endif
#if MXFA_KFRAG_REG
      xfrag[dt] = {pk2(0x3000, 0x3000), pk2(0x3000, 0x3000)};
#endif
    }
#pragma unroll
    for (int dt = 0; dt < MXFA_QK_TILES; ++dt) {
      V2 qf = qfrag[dt];
#if MXFA_V10_QFRAG_LATE
      {
        uint64_t w = *(const uint64_t *)(qsrc + dt * 16 + 4 * q4);
        if (!qvalid) w = 0;
        qf = {(uint32_t)w, (uint32_t)(w >> 32)};
      }
#endif
#ifdef MXFA_QFRAG_SMEM
      { uint16_t yv[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) yv[v] = sQ[cq * STRIDE + dt * 16 + 4 * q4 + v];
        qf = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])}; }
#endif
      auto r = __builtin_mxc_mma_16x16x16f16(xfrag[dt], qf, {0.f, 0.f, 0.f, 0.f});
#if MXFA_NO_QK_MMA
      /* Diagnostic: the QK product is replaced by a constant, but the K
       * fragment read stays alive, so the probe measures the cost of the QK
       * MMA alone.  The result is not an attention output. */
      qk[dt][0] = (float)(xfrag[dt][0] & 1) * 1e-20f;
      qk[dt][1] = (float)(xfrag[dt][1] & 1) * 1e-20f;
      qk[dt][2] = (float)(xfrag[dt][2] & 1) * 1e-20f;
      qk[dt][3] = (float)(xfrag[dt][3] & 1) * 1e-20f;
#else
      qk[dt][0] = (float)r[0]; qk[dt][1] = (float)r[1];
      qk[dt][2] = (float)r[2]; qk[dt][3] = (float)r[3];
#endif
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_s[j] = qk[0][j];
#pragma unroll
    for (int dt = 1; dt < MXFA_QK_TILES; ++dt)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc_s[j] += qk[dt][j];
#else
#pragma unroll
    for (int dt = 0; dt < MXFA_QK_TILES; ++dt) {
      uint16_t xv[4];
#pragma unroll
      for (int v = 0; v < 4; ++v)
        xv[v] = cK[cq * STRIDE + mxfa_swz(cq, dt * 16 + 4 * q4) + v];
      V2 xf = {pk2(xv[0], xv[1]), pk2(xv[2], xv[3])};
      V2 qf = qfrag[dt];
#if MXFA_V10_QFRAG_LATE
      {
        uint64_t w = *(const uint64_t *)(qsrc + dt * 16 + 4 * q4);
        if (!qvalid) w = 0;
        qf = {(uint32_t)w, (uint32_t)(w >> 32)};
      }
#endif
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
#endif

    /* ---- softmax: thread local over 4 consecutive keys ---- */
    if constexpr (STAGE >= 3) {
      float s[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int key = k0 + 4 * q4 + j;
        /* The softmax must use base e.  exp2(s - m) equals exp(s - m) only
         * after the score has been scaled by log2(e): changing the base is NOT
         * a harmless rescaling of the reference point m.  With MXFA_NAT_DOMAIN
         * the scores stay in the base-e domain and fa_exp2() is a plain exp. */
#ifdef MXFA_NAT_DOMAIN
        s[j] = (key < seq_len) ? acc_s[j] * scale : -3.0e38f;
#else
        s[j] = (key < seq_len) ? acc_s[j] * (scale * 1.4426950408889634f) : -3.0e38f;
#endif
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
        float corr = fa_exp2(m_prev - m_tile);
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
        p[j] = (s[j] > -1.0e38f) ? fa_exp2(s[j] - m_prev) : 0.f;
        lsum += p[j];
      }
      l_prev += lsum;
    }

    /* ---- PV: D[dim][query] = sum_key V[key][dim] * P[query][key] ----
     *
     * v8 (MXFA_V8_FRAG_HOIST): the eight V fragments are read before the
     * first PV MMA runs.  They are independent reads, so hoisting them lets
     * their latency overlap the arithmetic instead of preceding each MMA.
     */
    if constexpr (STAGE >= 4) {
      V2 pfrag = {pk2(fast_f2h(p[0]), fast_f2h(p[1])),
                  pk2(fast_f2h(p[2]), fast_f2h(p[3]))};
      constexpr int PVT = (MXFA_PV_TILES > 0) ? MXFA_PV_TILES : 1;
#if MXFA_V8_FRAG_HOIST
#if MXFA_V12_VFRAG_EARLY
      const V2 *yfrag = yfrag_early;
#else
      V2 yfrag[PVT];
#pragma unroll
      for (int dt = 0; dt < MXFA_PV_TILES; ++dt) {
        if constexpr (MXFA_V_TRANSPOSE) {
          yfrag[dt] = *(const V2 *)(cV
              + (size_t)(dt * 16 + cq) * V_STRIDE + 4 * q4);
        } else {
          uint16_t yv[4];
#pragma unroll
          for (int v = 0; v < 4; ++v)
            yv[v] = cV[(4 * q4 + v) * STRIDE +
                        mxfa_swz(4 * q4 + v, dt * 16 + cq)];
          yfrag[dt] = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])};
        }
      }
#endif
#endif
#pragma unroll
      for (int dt = 0; dt < MXFA_PV_TILES; ++dt) {
        V2 yf;
#if MXFA_V8_FRAG_HOIST
        yf = yfrag[dt];
#else
#if MXFA_V12_VFRAG_EARLY
        yf = yfrag_early[dt];
#else
        if constexpr (MXFA_V_TRANSPOSE) {
          yf = *(const V2 *)(cV
              + (size_t)(dt * 16 + cq) * V_STRIDE + 4 * q4);
        } else {
          uint16_t yv[4];
#pragma unroll
          for (int v = 0; v < 4; ++v)
            yv[v] = cV[(4 * q4 + v) * STRIDE +
                        mxfa_swz(4 * q4 + v, dt * 16 + cq)];
          yf = {pk2(yv[0], yv[1]), pk2(yv[2], yv[3])};
        }
#endif
#endif
#ifdef MXFA_VFRAG_REG
        yf = {pk2(0x3000, 0x3000), pk2(0x3000, 0x3000)};
#endif
        auto r = __builtin_mxc_mma_16x16x16f16(yf, pfrag,
                                                {acc_o[dt][0], acc_o[dt][1],
                                                 acc_o[dt][2], acc_o[dt][3]});
#if MXFA_NO_PV_MMA
        /* Diagnostic: the PV product is replaced by a constant, but the V
         * fragment read stays alive, so the probe measures the cost of the PV
         * MMA alone.  The result is not an attention output. */
        acc_o[dt][0] += (float)(yf[0] & 1) * 1e-20f;
        acc_o[dt][1] += (float)(yf[1] & 1) * 1e-20f;
        acc_o[dt][2] += (float)(yf[2] & 1) * 1e-20f;
        acc_o[dt][3] += (float)(yf[3] & 1) * 1e-20f;
#else
        acc_o[dt][0] = (float)r[0]; acc_o[dt][1] = (float)r[1];
        acc_o[dt][2] = (float)r[2]; acc_o[dt][3] = (float)r[3];
#endif
      }
    }
    }   /* end of the "this warp has work in this group" block */

#if MXFA_V4_REGPREFETCH
    /* ---- publish the prefetched tile into the shared buffer ---- */
    if constexpr (STAGE >= 2) {
      /* With alternating buffers the publish goes into the buffer the next
       * iteration reads, so it no longer waits for this iteration's MMA. */
      const int pub = MXFA_V9_ALT_BUF ? (warp * BUFFER_COUNT + ((it + 1) & 1)) : cur;
      uint16_t *pK = sK + pub * KT * STRIDE;
      uint16_t *pV = sV + pub * V_ROWS * V_STRIDE;
      /* The MMA of this tile has to be done reading the shared buffer before
       * the next tile overwrites it. */
#ifdef MXFA_WARP_BARRIER
      __syncwarp();
#else
      __syncthreads();
#endif
      if (has_next) {
#pragma unroll
        for (int j = 0; j < NLD; ++j) {
          const int i = lane + j * 64;
          const int row = i / VPT;
          const int col = (i - row * VPT) * VPR;
#if MXFA_V4_PREFETCH_DEPTH >= 2
          /* depth 2: the staging sets alternate, so the tile one step ahead
           * lives in the set that was filled two iterations ago. */
          if (it & 1) {
#if MXFA_V2_LOAD16
            *(V4U *)(pK + row * STRIDE + mxfa_swz(row, col)) = kreg[j];
            store_v_fragment16<MXFA_V_TRANSPOSE>(pV, row, col, V_STRIDE, vreg[j]);
#else
            *(V2U *)(pK + row * STRIDE + mxfa_swz(row, col)) = kreg[j];
            store_v_fragment<MXFA_V_TRANSPOSE>(pV, row, col, V_STRIDE, vreg[j]);
#endif
          } else {
#if MXFA_V2_LOAD16
            *(V4U *)(pK + row * STRIDE + mxfa_swz(row, col)) = kreg_b[j];
            store_v_fragment16<MXFA_V_TRANSPOSE>(pV, row, col, V_STRIDE, vreg_b[j]);
#else
            *(V2U *)(pK + row * STRIDE + mxfa_swz(row, col)) = kreg_b[j];
            store_v_fragment<MXFA_V_TRANSPOSE>(pV, row, col, V_STRIDE, vreg_b[j]);
#endif
          }
#elif MXFA_V2_LOAD16
          *(V4U *)(pK + row * STRIDE + mxfa_swz(row, col)) = kreg[j];
          store_v_fragment16<MXFA_V_TRANSPOSE>(
              pV, row, col, V_STRIDE, vreg[j]);
#else
          *(V2U *)(pK + row * STRIDE + mxfa_swz(row, col)) = kreg[j];
          store_v_fragment<MXFA_V_TRANSPOSE>(
              pV, row, col, V_STRIDE, vreg[j]);
#endif
        }
#ifdef MXFA_WARP_BARRIER
        __syncwarp();
#else
        __syncthreads();
#endif
      }
    }
#endif
    /* rotate the page ids for the next iteration */
    p_cur = p_nxt;
    blk_cur0 = blk_nxt0;
    blk_cur1 = blk_nxt1;
  }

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
    l_g = l_prev * fa_exp2(m_prev - m_g);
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
      l_all += lw * fa_exp2(mw - m_all);
    }
    float inv_l = (l_all > 0.f) ? (1.f / l_all) : 0.f;
    if constexpr (NWARP == 2) {
      const int other_warp = (warp + 1) % NWARP;
      float m_other = ml[(other_warp * 16 + cq) * 2 + 0];
      float my_scale = fa_exp2(m_g - m_all);
      float other_scale = fa_exp2(m_other - m_all);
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
            float weight = fa_exp2(mw - m_all);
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

#ifndef MXFA_COMBINE_V3
#define MXFA_COMBINE_V3 0
#endif

#ifndef MXFA_COMBINE_V3_WIDE
#define MXFA_COMBINE_V3_WIDE 0
#endif

#ifndef MXFA_COMBINE_V5
#define MXFA_COMBINE_V5 0
#endif

#ifndef MXFA_COMBINE_V5_CHUNK
#define MXFA_COMBINE_V5_CHUNK 8
#endif

#ifndef MXFA_COMBINE_WARPS
#define MXFA_COMBINE_WARPS 4
#endif

#ifndef MXFA_CLAMP_PAGE
#define MXFA_CLAMP_PAGE 0
#endif

/* Combine v3: one 64-lane warp per (batch, kv head, query head) group.
 *
 * v1 gave every output element its own thread.  Every thread then recomputed
 * the split weights: three integer divisions with runtime divisors to find its
 * position, num_splits loads of the log-sum-exp values and num_splits
 * exponentials - all of it for a value that is shared by the 128 threads of
 * the group.  The merge moves only a few megabytes, so it is instruction
 * bound, not bandwidth bound: the C500 measured 100 GB/s on it while the
 * decode kernel reads 1360 GB/s.
 *
 * v3 gives every group a warp.  The warp reads the split maxima and sums
 * into shared memory first, so every lane can reduce them without overwriting
 * the per-split values it still needs for the weights, and the 64 lanes then
 * walk the head dimension with one element each: the 128 elements of a group
 * are two coalesced 512-byte reads per split.
 *
 * The arithmetic order is the order of v1 - the same maximum, the same
 * exponentials, the same sequential sums - so the merged result is bit for bit
 * the result of v1.  (A first version reduced the maxima with a warp shuffle
 * and then used the reduced value as the per-split maximum; every weight
 * became one and the merge was wrong.  The element-wise comparison against v1
 * is what caught it.)
 */
template <int STATIC_SPLITS>
__global__ void mma_combine_v3_kernel(const float *__restrict__ op,
                                      const float *__restrict__ lp,
                                      uint16_t *__restrict__ out,
                                      int B, int Hkv, int GQ, int D,
                                      int num_splits) {
  __shared__ float s_m[8][64];      /* the split maxima, per warp */
  __shared__ float s_l[8][64];      /* the split sums, per warp */
  __shared__ float s_w[8][64];      /* the split weights, per warp */
  const int lane = threadIdx.x & 63;
  const int warp = threadIdx.x >> 6;
  const int group = blockIdx.x * (int)(blockDim.x >> 6) + warp;
  if (group >= B * Hkv * GQ) return;
  const int q = group % GQ;
  const int kvh = (group / GQ) % Hkv;
  const int b = group / (GQ * Hkv);

  const int ns = (STATIC_SPLITS > 0) ? STATIC_SPLITS : num_splits;
  const size_t lse_row = (size_t)q * 4;
  if (lane < ns) {
    const size_t slot = ((size_t)lane * B + b) * Hkv + kvh;
    s_m[warp][lane] = lp[slot * GQ * 4 + lse_row + 0];
    s_l[warp][lane] = lp[slot * GQ * 4 + lse_row + 1];
  }
  __syncwarp();

  /* every lane reads the same maxima, so every lane gets the same maximum */
  float m_all = -3.0e38f;
  for (int sp = 0; sp < ns; ++sp) m_all = fmaxf(m_all, s_m[warp][sp]);
  float w = 0.f;
  if (lane < ns) {
    w = fa_exp2(s_m[warp][lane] - m_all);
    s_w[warp][lane] = w;
  }
  __syncwarp();

  /* the same sequential sum as v1, so the result is bit for bit v1's */
  float l_all = 0.f;
  for (int sp = 0; sp < ns; ++sp) l_all += s_l[warp][sp] * s_w[warp][sp];
  const float inv_l = (l_all > 0.f) ? (1.f / l_all) : 0.f;

  const size_t obase = (size_t)group * D;
  for (int d = lane; d < D; d += 64) {
    float acc = 0.f;
    if constexpr (STATIC_SPLITS > 0) {
#pragma unroll
      for (int sp = 0; sp < STATIC_SPLITS; ++sp) {
        const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
        acc += op[(slot * GQ + (size_t)q) * D + d] * s_w[warp][sp];
      }
    } else {
      for (int sp = 0; sp < ns; ++sp) {
        const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
        acc += op[(slot * GQ + (size_t)q) * D + d] * s_w[warp][sp];
      }
    }
    out[obase + d] = fast_f2h(acc * inv_l);
  }
}

/*
 * Combine v5: the arithmetic of v3 with the split partials read in chunks.
 *
 * v3 walks the split dimension one load at a time.  The compiler keeps that
 * chain serial, because unrolling all of it would need one register per
 * split, so the merge pays one memory latency per split.  In the serving
 * regime that is invisible: the merge has one warp per (batch, kv head,
 * query head) group and a batch of 64 gives it 2048 warps.  In the single
 * request regime the same kernel has 32 warps for Qwen3-4B, and there the
 * chain is the whole cost - the merge alone took 39 us at 32 splits and
 * 44 us at 64, against a decode of 79 and 68 us.
 *
 * v5 reads CHUNK splits at a time, so the chain is ns / CHUNK rounds long
 * and several loads are in flight.  The accumulation order over the splits
 * is unchanged, so the result is bit for bit v3's.
 */
template <int STATIC_SPLITS, int CHUNK>
__global__ void mma_combine_v5_kernel(const float *__restrict__ op,
                                      const float *__restrict__ lp,
                                      uint16_t *__restrict__ out,
                                      int B, int Hkv, int GQ, int D,
                                      int num_splits) {
  __shared__ float s_m[8][64];      /* the split maxima, per warp */
  __shared__ float s_l[8][64];      /* the split sums, per warp */
  __shared__ float s_w[8][64];      /* the split weights, per warp */
  const int lane = threadIdx.x & 63;
  const int warp = threadIdx.x >> 6;
  const int group = blockIdx.x * (int)(blockDim.x >> 6) + warp;
  if (group >= B * Hkv * GQ) return;
  const int q = group % GQ;
  const int kvh = (group / GQ) % Hkv;
  const int b = group / (GQ * Hkv);

  const int ns = (STATIC_SPLITS > 0) ? STATIC_SPLITS : num_splits;
  const size_t lse_row = (size_t)q * 4;
  if (lane < ns) {
    const size_t slot = ((size_t)lane * B + b) * Hkv + kvh;
    s_m[warp][lane] = lp[slot * GQ * 4 + lse_row + 0];
    s_l[warp][lane] = lp[slot * GQ * 4 + lse_row + 1];
  }
  __syncwarp();

  float m_all = -3.0e38f;
  for (int sp = 0; sp < ns; ++sp) m_all = fmaxf(m_all, s_m[warp][sp]);
  if (lane < ns) {
    s_w[warp][lane] = fa_exp2(s_m[warp][lane] - m_all);
  }
  __syncwarp();

  float l_all = 0.f;
  for (int sp = 0; sp < ns; ++sp) l_all += s_l[warp][sp] * s_w[warp][sp];
  const float inv_l = (l_all > 0.f) ? (1.f / l_all) : 0.f;

  const size_t obase = (size_t)group * D;
  /* The head dimension, exactly like v3: every lane owns the elements of its
   * own lane index in steps of 64.  The split dimension is read in chunks, so
   * that several loads are in flight at the same time; the accumulation order
   * over the splits is unchanged, so the result is bit for bit v3's. */
  for (int d = lane; d < D; d += 64) {
    float acc = 0.f;
    for (int sp0 = 0; sp0 < ns; sp0 += CHUNK) {
      float v[CHUNK];
      if constexpr (STATIC_SPLITS > 0 && (STATIC_SPLITS % CHUNK) == 0) {
        /* the split count is a compile time constant, so the loads carry no
         * condition and the compiler can issue all of them at once */
#pragma unroll
        for (int c = 0; c < CHUNK; ++c) {
          const size_t slot = ((size_t)(sp0 + c) * B + b) * Hkv + kvh;
          v[c] = op[(slot * GQ + (size_t)q) * D + d];
        }
      } else {
        const int n = min(CHUNK, ns - sp0);
#pragma unroll
        for (int c = 0; c < CHUNK; ++c) {
          const size_t slot = ((size_t)(sp0 + c) * B + b) * Hkv + kvh;
          v[c] = (c < n) ? op[(slot * GQ + (size_t)q) * D + d] : 0.f;
        }
      }
#pragma unroll
      for (int c = 0; c < CHUNK; ++c) {
        acc += v[c] * s_w[warp][sp0 + c];
      }
    }
    out[obase + d] = fast_f2h(acc * inv_l);
  }
}

#ifndef MXFA_COMBINE_V7
#define MXFA_COMBINE_V7 0
#endif

#ifndef MXFA_COMBINE_V7_WARPS
#define MXFA_COMBINE_V7_WARPS 4
#endif

#ifndef MXFA_COMBINE_V7_MAX_GROUPS
#define MXFA_COMBINE_V7_MAX_GROUPS 0
#endif

/*
 * Combine v7: the warps of one CTA cooperate on one group.
 *
 * v3 gave every group one warp, and that warp walked the splits one load at a
 * time.  The merge is not bandwidth bound.  In the single request regime it
 * moves one megabyte, which is 0.7 us at the measured 1433 GB/s, so what it
 * pays is the latency of the chain of dependent loads.  Qwen3-4B at batch 1 has
 * 32 groups, so the whole merge ran on 32 warps and every one of them paid 64
 * dependent loads of about 130 ns each.  That is the 8 to 13 us the merge cost
 * inside the captured graph, and it is the difference between our kernel and
 * the vendor's: the decode alone is 23.8 % faster, the merge gives it back.
 *
 * v5 shortened the chain inside one warp and paid for the shorter chain in
 * registers: 170 registers per thread leave two warps per PEU, and a latency
 * bound kernel does not want occupancy, it wants short chains.
 *
 * v7 splits the split dimension across the warps of a CTA instead.  Warp w
 * takes the splits w, w + WARPS, ... , so the chain of a warp is ns / WARPS
 * loads long, the loads of one warp do not depend on each other, and the warps
 * of the CTA reduce their partial sums through the shared memory at the end.
 * One CTA handles one group, so the grid is the number of groups.
 *
 * The maximum over the splits is reduced inside every warp with a shuffle, so
 * no barrier is needed for it.  The sums of the splits are summed warp by warp
 * instead of in the order of the split index, so the result is not bit for bit
 * v1's; the difference is the rounding of a float32 sum of at most 64 terms,
 * which is far inside the 1e-3 error gate of the routing table.
 */
template <int STATIC_SPLITS, int WARPS, int D>
__global__ void mma_combine_v7_kernel(const float *__restrict__ op,
                                      const float *__restrict__ lp,
                                      uint16_t *__restrict__ out,
                                      int B, int Hkv, int GQ, int HD,
                                      int num_splits) {
  constexpr int DPT = (D + 63) / 64;
  __shared__ float s_m[64];              /* the split maxima of the group */
  __shared__ float s_l[64];              /* the split sums of the group */
  __shared__ float s_acc[WARPS][DPT * 64]; /* the partial sums of the warps */
  __shared__ float s_wl[WARPS];          /* the partial sums of the split sums */

  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int warp = tid >> 6;
  const int group = blockIdx.x;
  if (group >= B * Hkv * GQ) return;

  const int q = group % GQ;
  const int kvh = (group / GQ) % Hkv;
  const int b = group / (GQ * Hkv);
  const int ns = (STATIC_SPLITS > 0) ? STATIC_SPLITS : num_splits;
  const size_t lse_row = (size_t)q * 4;

  /* the maxima and the sums of the splits of this group.  The lanes that own
   * no split write the neutral element, so the reduction below is branch free. */
  float m_me = -3.0e38f;
  float l_me = 0.f;
  if (lane < ns) {
    const size_t slot = ((size_t)lane * B + b) * Hkv + kvh;
    m_me = lp[slot * GQ * 4 + lse_row + 0];
    l_me = lp[slot * GQ * 4 + lse_row + 1];
  }
  s_m[lane] = m_me;
  s_l[lane] = l_me;
  __syncthreads();

  /* the maximum over the splits of the group.  Every warp reduces the same 64
   * values, so every warp gets the same maximum without a barrier.  The warp
   * of this kernel is 64 lanes wide, so the butterfly has to start at offset
   * 32; starting at 16 reduces only half of the lanes and leaves the two
   * halves with different maxima, which weights the splits wrongly. */
  float m_all = s_m[lane];
#pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    m_all = fmaxf(m_all, __shfl_xor_sync(FULL_MASK64, m_all, off));
  }

  float acc[DPT];
#pragma unroll
  for (int i = 0; i < DPT; ++i) acc[i] = 0.f;
  float lsum = 0.f;

  if constexpr (STATIC_SPLITS > 0 && (STATIC_SPLITS % WARPS) == 0) {
    /* the split count is a compile time constant, so the loop is unrolled and
     * all the loads of a warp are in flight at the same time */
#pragma unroll
    for (int sp0 = 0; sp0 < STATIC_SPLITS; sp0 += WARPS) {
      const int sp = sp0 + warp;
      const float w = fa_exp2(s_m[sp] - m_all);
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      const float *opbase = op + (slot * GQ + (size_t)q) * HD;
#pragma unroll
      for (int i = 0; i < DPT; ++i) {
        const int d = lane + i * 64;
        if (d < D) acc[i] += opbase[d] * w;
      }
      lsum += s_l[sp] * w;
    }
  } else {
    for (int sp = warp; sp < ns; sp += WARPS) {
      const float w = fa_exp2(s_m[sp] - m_all);
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      const float *opbase = op + (slot * GQ + (size_t)q) * HD;
#pragma unroll
      for (int i = 0; i < DPT; ++i) {
        const int d = lane + i * 64;
        if (d < D) acc[i] += opbase[d] * w;
      }
      lsum += s_l[sp] * w;
    }
  }

#pragma unroll
  for (int i = 0; i < DPT; ++i) {
    const int d = lane + i * 64;
    if (d < D) s_acc[warp][d] = acc[i];
  }
  s_wl[warp] = lsum;
  __syncthreads();

  /* The final sum.  A CTA of one warp has 64 threads and a head dimension of
   * 128, so the elements are walked in steps of the block size instead of one
   * element per thread. */
  for (int d = tid; d < D; d += (int)blockDim.x) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) a += s_acc[w][d];
    float l = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) l += s_wl[w];
    const float inv_l = (l > 0.f) ? (1.f / l) : 0.f;
    out[(size_t)group * D + d] = fast_f2h(a * inv_l);
  }
}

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

/* Launch the v7 merge.  The head dimension and the split count are template
 * parameters, so both are dispatched at run time; the function returns false
 * when the shape has no v7 specialisation and the caller falls back to v3. */
template <int WARPS>
static bool launch_combine_v7(const float *op, const float *lp, uint16_t *out,
                              int B, int Hkv, int GQ, int D, int num_splits,
                              mcStream_t stream) {
  const int groups = B * Hkv * GQ;
  if (groups <= 0) return true;
  const int threads = 64 * WARPS;
#define V7_LAUNCH(NS, DD) \
  mma_combine_v7_kernel<NS, WARPS, DD><<<groups, threads, 0, stream>>>( \
      op, lp, out, B, Hkv, GQ, D, num_splits)
#define V7_BY_D(NS) \
  do { \
    switch (D) { \
      case 64: V7_LAUNCH(NS, 64); break; \
      case 128: V7_LAUNCH(NS, 128); break; \
      case 256: V7_LAUNCH(NS, 256); break; \
      default: return false; \
    } \
  } while (0)
  switch (num_splits) {
    case 1: V7_BY_D(1); break;
    case 2: V7_BY_D(2); break;
    case 4: V7_BY_D(4); break;
    case 8: V7_BY_D(8); break;
    case 16: V7_BY_D(16); break;
    case 32: V7_BY_D(32); break;
    case 64: V7_BY_D(64); break;
    default: V7_BY_D(0); break;
  }
#undef V7_BY_D
#undef V7_LAUNCH
  return true;
}

extern "C" void mma_combine_run(const void *o_scratch, const void *lse_scratch,
                                void *O, int B, int Hkv, int GQ, int D,
                                int num_splits, void *stream) {
#if MXFA_COMBINE_V7
  /* The cooperative merge: the warps of a CTA share the splits of one group.
   *
   * It wins where the merge is latency bound, which is the single request
   * regime: there the group count is small, so the whole merge runs on a few
   * warps and every one of them pays the full latency of the split chain.
   * It loses where the merge is bandwidth bound, which is the serving regime
   * with many requests: there the eight warps of a CTA read eight different
   * splits at the same time and the memory system prefers one stream.
   *
   * MXFA_COMBINE_V7_MAX_GROUPS is the crossover.  Zero means that the
   * cooperative merge is always used, which is what the builds of the
   * measurement round used; a positive value falls back to v3 above it.  The
   * decision is a host side one on the batch and the head counts, so it is
   * baked into a captured graph without touching the device. */
  if (num_splits <= 64 &&
      (MXFA_COMBINE_V7_MAX_GROUPS == 0 ||
       B * Hkv * GQ <= MXFA_COMBINE_V7_MAX_GROUPS)) {
    if (launch_combine_v7<MXFA_COMBINE_V7_WARPS>(
            (const float *)o_scratch, (const float *)lse_scratch, (uint16_t *)O,
            B, Hkv, GQ, D, num_splits, (mcStream_t)stream))
      return;
  }
#endif
#if MXFA_COMBINE_V5
  /* The chunked merge: the same arithmetic as v3, but the split partials are
   * read CHUNK at a time so that the load chain is shorter. */
  {
    const int groups = B * Hkv * GQ;
    const int threads = 64 * MXFA_COMBINE_WARPS;
    const int blocks = (groups + MXFA_COMBINE_WARPS - 1) / MXFA_COMBINE_WARPS;
#define LAUNCH_COMBINE_V5(NS) \
  mma_combine_v5_kernel<NS, MXFA_COMBINE_V5_CHUNK><<<blocks, threads, 0, (mcStream_t)stream>>>( \
      (const float *)o_scratch, (const float *)lse_scratch, (uint16_t *)O, \
      B, Hkv, GQ, D, num_splits); return;
    switch (num_splits) {
      case 1: LAUNCH_COMBINE_V5(1)
      case 2: LAUNCH_COMBINE_V5(2)
      case 4: LAUNCH_COMBINE_V5(4)
      case 8: LAUNCH_COMBINE_V5(8)
      case 16: LAUNCH_COMBINE_V5(16)
      case 32: LAUNCH_COMBINE_V5(32)
      case 64: LAUNCH_COMBINE_V5(64)
      default: LAUNCH_COMBINE_V5(0)
    }
#undef LAUNCH_COMBINE_V5
  }
#endif
#if MXFA_COMBINE_V3
  /* The weights of one group live in the shared memory of its warp, so the
   * kernel needs one warp per group and at most 64 splits. */
  if (num_splits <= 64) {
    const int groups = B * Hkv * GQ;
    const int threads = 64 * MXFA_COMBINE_WARPS;
    const int blocks = (groups + MXFA_COMBINE_WARPS - 1) / MXFA_COMBINE_WARPS;
#define LAUNCH_COMBINE_V3(NS) \
  mma_combine_v3_kernel<NS><<<blocks, threads, 0, (mcStream_t)stream>>>( \
      (const float *)o_scratch, (const float *)lse_scratch, (uint16_t *)O, \
      B, Hkv, GQ, D, num_splits); return;
    switch (num_splits) {
      case 1: LAUNCH_COMBINE_V3(1)
      case 2: LAUNCH_COMBINE_V3(2)
      case 4: LAUNCH_COMBINE_V3(4)
      case 8: LAUNCH_COMBINE_V3(8)
      case 16: LAUNCH_COMBINE_V3(16)
#if MXFA_COMBINE_V3_WIDE
      /* The production shape runs 32 splits.  The generic template keeps the
       * split count in a register, so the three integer divisions that find
       * a split's position and the exponential loop stay runtime work, and
       * the merge is instruction bound rather than bandwidth bound.  A
       * specialised template turns both into compile time constants. */
      case 32: LAUNCH_COMBINE_V3(32)
      case 64: LAUNCH_COMBINE_V3(64)
#endif
      default: LAUNCH_COMBINE_V3(0)
    }
#undef LAUNCH_COMBINE_V3
  }
#endif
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
  constexpr int STRIDE = MXFA_EFF_STRIDE(D);
  constexpr int V_STRIDE = MXFA_V_TRANSPOSE ? (16 + 16) : STRIDE;
  constexpr int V_ROWS = MXFA_V_TRANSPOSE ? D : 16;
  constexpr int BUFFER_COUNT = MXFA_SINGLE_BUFFER ? 1 : 2;
  constexpr int Q_ROWS = (MXFA_Q_IN_K_BUFFER || MXFA_V9_QREG) ? 0 : 16;
  constexpr int DT = D / 16;
  constexpr int STAGING_SMEM =
      (BUFFER_COUNT * NWARP * 16 * STRIDE
       + BUFFER_COUNT * NWARP * V_ROWS * V_STRIDE
       + Q_ROWS * STRIDE)
      * (int)sizeof(uint16_t);
  constexpr int REDUCTION_SMEM =
      NWARP > 1
      ? (64 * NWARP * DT * 4 + NWARP * 16 * 2) * (int)sizeof(float)
      : 0;
  constexpr int SMEM =
      (STAGING_SMEM > REDUCTION_SMEM ? STAGING_SMEM : REDUCTION_SMEM) +
      MXFA_SMEM_PAD_BYTES;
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
  constexpr int STRIDE = MXFA_EFF_STRIDE(D);
  constexpr int V_STRIDE = MXFA_V_TRANSPOSE ? (16 + 16) : STRIDE;
  constexpr int V_ROWS = MXFA_V_TRANSPOSE ? D : 16;
  constexpr int BUFFER_COUNT = MXFA_SINGLE_BUFFER ? 1 : 2;
  constexpr int Q_ROWS = (MXFA_Q_IN_K_BUFFER || MXFA_V9_QREG) ? 0 : 16;
  constexpr int DT = D / 16;
  constexpr int STAGING_SMEM =
      (BUFFER_COUNT * NWARP * 16 * STRIDE + BUFFER_COUNT * NWARP * V_ROWS * V_STRIDE +
       Q_ROWS * STRIDE)
      * (int)sizeof(uint16_t);
  constexpr int REDUCTION_SMEM =
      NWARP > 1 ? (64 * NWARP * DT * 4 + NWARP * 16 * 2) * (int)sizeof(float) : 0;
  constexpr int SMEM =
      (STAGING_SMEM > REDUCTION_SMEM ? STAGING_SMEM : REDUCTION_SMEM) +
      MXFA_SMEM_PAD_BYTES;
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
