// The merge of v9: the merge of v8 with the head dimension split over more
// CTAs.
//
// The merge of v8 gives one CTA to one group, and a group is one (batch, KV
// head, query head), so the grid of the merge is the number of groups: 32 of
// them at one request, on a card with 104 SMs.  The merge of v8 is bound by
// that number: the warp count of its CTA changes nothing, because the work of
// a group stays in its CTA however many warps share it.
//
// The work of a group is a sum over the splits for every one of the head
// dimensions, and the sum over the splits does not couple the dimensions.  So
// the dimensions of a group can be split over several CTAs: each CTA takes a
// slice of the dimensions of the group, and the grid becomes the number of
// groups times the number of slices.  Every CTA reads a fraction of the
// partials, and the card has 104 SMs to read them with.
//
// The value of the split is the same for every dimension of the head, so the
// result of the merge of v9 is the result of the merge of v8.
#include <stdio.h>
#include <string.h>
#include <math.h>

#if MXFA_NATIVE_HALF_CONVERT
#include <common/maca_fp16.h>
#endif

#ifndef MXFA_COMBINE_V9_WARPS
#define MXFA_COMBINE_V9_WARPS 8
#endif

#ifndef MXFA_COMBINE_V9_MAX_SPLITS
#define MXFA_COMBINE_V9_MAX_SPLITS 256
#endif

/* The number of CTAs that share the dimensions of one group. */
#ifndef MXFA_COMBINE_V9_DIM_BLOCKS
#define MXFA_COMBINE_V9_DIM_BLOCKS 2
#endif

#ifndef FULL_MASK64
#define FULL_MASK64 0xFFFFFFFFFFFFFFFFULL
#endif

/* The softmax exponent in the log2 domain, see the note in the decode
 * kernel: __builtin_exp2f measured faster than __expf(x*ln2) on this
 * device. */
static __device__ __forceinline__ float fa_exp2(float x) {
  return __builtin_exp2f(x);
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
    int shift = 14 - e;
    if (shift < 0) return (unsigned short)sign;
    unsigned int sub = (man >> shift) & ((1u << (24 - shift)) - 1u);
    unsigned short h = (unsigned short)(sign | (sub & 0x3FFu));
    if ((man & ((1u << shift) - 1u)) != 0u) h |= 1u;
    return h;
  }
  return (unsigned short)(sign | ((unsigned int)(e & 0x1Fu) << 10) |
                          (man >> 13));
#endif
}

/* The merge of v9.
 *
 * One CTA for one (group, slice of the head dimension).  The warps of the CTA
 * share the splits of the group, and the lanes own the dimensions of the
 * slice.
 */
template <int STATIC_SPLITS, int WARPS, int D, int DIM_BLOCKS>
__global__ void mma_combine_v9_kernel(const float *__restrict__ op,
                                      const float *__restrict__ lp,
                                      uint16_t *__restrict__ out,
                                      int B, int Hkv, int GQ, int HD,
                                      int num_splits) {
  constexpr int DIMS = D / DIM_BLOCKS;       /* the dimensions of this CTA */
  constexpr int DPT = (DIMS + 63) / 64;      /* the dimensions one lane owns */
  constexpr int MAX_SPLITS =
      (STATIC_SPLITS > 0) ? STATIC_SPLITS : MXFA_COMBINE_V9_MAX_SPLITS;
  /* the splits one lane owns */
  constexpr int SPL = (MAX_SPLITS + 63) / 64;

  __shared__ float s_m[MAX_SPLITS];               /* the split maxima */
  __shared__ float s_l[MAX_SPLITS];               /* the split sums */
  __shared__ float s_acc[WARPS][DPT * 64];        /* the partial sums */
  __shared__ float s_wl[WARPS];                   /* the partial sums of the sums */

  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int warp = tid >> 6;
  const int group = blockIdx.x / DIM_BLOCKS;
  const int d0 = (blockIdx.x % DIM_BLOCKS) * DIMS;
  if (group >= B * Hkv * GQ) return;

  const int q = group % GQ;
  const int kvh = (group / GQ) % Hkv;
  const int b = group / (GQ * Hkv);
  const int ns = (STATIC_SPLITS > 0) ? STATIC_SPLITS : num_splits;
  const size_t lse_row = (size_t)q * 4;

  /* Every lane owns the splits {lane, lane + 64, ...}.  The pairs are staged
   * indexed by the split, which is the index the reduction below reads, so
   * the number of splits is not limited by the width of a warp. */
  float m_me = -3.0e38f;
#pragma unroll
  for (int k = 0; k < SPL; ++k) {
    const int sp = lane + k * 64;
    if (sp < ns) {
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      const float m = lp[slot * GQ * 4 + lse_row + 0];
      const float l = lp[slot * GQ * 4 + lse_row + 1];
      s_m[sp] = m;
      s_l[sp] = l;
      m_me = fmaxf(m_me, m);
    }
  }
  __syncthreads();

  /* The maximum over the splits of the group.  Every warp reduces the same
   * sixty four values, so every warp gets the same maximum without a
   * barrier.  The warp of this kernel is 64 lanes wide, so the butterfly has
   * to start at offset 32. */
  float m_all = m_me;
#pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    m_all = fmaxf(m_all, __shfl_xor_sync(FULL_MASK64, m_all, off));
  }

  float acc[DPT];
#pragma unroll
  for (int i = 0; i < DPT; ++i) acc[i] = 0.f;
  float lsum = 0.f;

  /* The splits of this warp.  The count is a compile time constant, so the
   * loop is unrolled and the loads of the partials are in flight at the same
   * time.
   *
   * Two things are new against the merge of v8.  The first is that the count
   * does not have to be a power of two: the merge of v8 has a template for
   * every power of two and falls back to the runtime loop for everything else,
   * and the counts that win at a long context are 52, 88 and 92 - none of them
   * a power of two, so the count of the table was paying for the runtime loop.
   * The second is that the count does not have to be a multiple of the warp
   * count either: the splits that the warp does not own are skipped, and the
   * loop stays unrolled.  When the count is a multiple of the warp count the
   * guard is not needed at all, and that is the path the compiler can hoist
   * the loads of every split out of. */
  if constexpr (STATIC_SPLITS > 0 && (STATIC_SPLITS % WARPS) == 0) {
#pragma unroll
    for (int sp0 = 0; sp0 < STATIC_SPLITS; sp0 += WARPS) {
      const int sp = sp0 + warp;
      const float w = fa_exp2(s_m[sp] - m_all);
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      const float *opbase = op + (slot * GQ + (size_t)q) * HD + d0;
#pragma unroll
      for (int i = 0; i < DPT; ++i) {
        const int d = lane + i * 64;
        if (d < DIMS) acc[i] += opbase[d] * w;
      }
      lsum += s_l[sp] * w;
    }
  } else if constexpr (STATIC_SPLITS > 0) {
#pragma unroll
    for (int sp0 = 0; sp0 < STATIC_SPLITS; sp0 += WARPS) {
      const int sp = sp0 + warp;
      if (sp < STATIC_SPLITS) {
        const float w = fa_exp2(s_m[sp] - m_all);
        const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
        const float *opbase = op + (slot * GQ + (size_t)q) * HD + d0;
#pragma unroll
        for (int i = 0; i < DPT; ++i) {
          const int d = lane + i * 64;
          if (d < DIMS) acc[i] += opbase[d] * w;
        }
        lsum += s_l[sp] * w;
      }
    }
  } else {
    for (int sp = warp; sp < ns; sp += WARPS) {
      const float w = fa_exp2(s_m[sp] - m_all);
      const size_t slot = ((size_t)sp * B + b) * Hkv + kvh;
      const float *opbase = op + (slot * GQ + (size_t)q) * HD + d0;
#pragma unroll
      for (int i = 0; i < DPT; ++i) {
        const int d = lane + i * 64;
        if (d < DIMS) acc[i] += opbase[d] * w;
      }
      lsum += s_l[sp] * w;
    }
  }

#pragma unroll
  for (int i = 0; i < DPT; ++i) {
    const int d = lane + i * 64;
    if (d < DIMS) s_acc[warp][d] = acc[i];
  }
  s_wl[warp] = lsum;
  __syncthreads();

  /* The final sum.  The elements of the group are walked in steps of the
   * block size instead of one element per thread. */
  for (int d = tid; d < DIMS; d += (int)blockDim.x) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) a += s_acc[w][d];
    float l = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) l += s_wl[w];
    const float inv_l = (l > 0.f) ? (1.f / l) : 0.f;
    out[(size_t)group * D + d0 + d] = fast_f2h(a * inv_l);
  }
}

/* The launcher.  The number of splits and the head dimension are compile
 * time constants for the counts that matter, so the loop over the splits of
 * the kernel is unrolled. */
extern "C" void mma_combine_v9_run(const void *o_scratch,
                                   const void *lse_scratch, void *O,
                                   int B, int Hkv, int GQ, int D,
                                   int num_splits, void *stream) {
  const int groups = B * Hkv * GQ;
  if (groups <= 0) return;
  if (num_splits < 1) return;
  if (num_splits > MXFA_COMBINE_V9_MAX_SPLITS) return;
  const int threads = 64 * MXFA_COMBINE_V9_WARPS;
  constexpr int DBLOCKS = MXFA_COMBINE_V9_DIM_BLOCKS;

#define V9_LAUNCH(NS, DD)                                                  \
  mma_combine_v9_kernel<NS, MXFA_COMBINE_V9_WARPS, DD, DBLOCKS>            \
      <<<groups * DBLOCKS, threads, 0, (mcStream_t)stream>>>(              \
          (const float *)o_scratch, (const float *)lse_scratch,            \
          (uint16_t *)O, B, Hkv, GQ, DD, num_splits)

#define V9_BY_D(NS)                                                        \
  do {                                                                     \
    switch (D) {                                                           \
      case 64: V9_LAUNCH(NS, 64); break;                                   \
      case 128: V9_LAUNCH(NS, 128); break;                                 \
      case 256: V9_LAUNCH(NS, 256); break;                                 \
      default: return;                                                     \
    }                                                                      \
  } while (0)

  switch (num_splits) {
    case 1: V9_BY_D(1); break;
    case 2: V9_BY_D(2); break;
    case 4: V9_BY_D(4); break;
    case 8: V9_BY_D(8); break;
    case 16: V9_BY_D(16); break;
    case 32: V9_BY_D(32); break;
    case 40: V9_BY_D(40); break;
    case 44: V9_BY_D(44); break;
    case 48: V9_BY_D(48); break;
    case 52: V9_BY_D(52); break;
    case 56: V9_BY_D(56); break;
    case 60: V9_BY_D(60); break;
    case 64: V9_BY_D(64); break;
    case 68: V9_BY_D(68); break;
    case 72: V9_BY_D(72); break;
    case 76: V9_BY_D(76); break;
    case 80: V9_BY_D(80); break;
    case 84: V9_BY_D(84); break;
    case 88: V9_BY_D(88); break;
    case 92: V9_BY_D(92); break;
    case 96: V9_BY_D(96); break;
    case 128: V9_BY_D(128); break;
    case 256: V9_BY_D(256); break;
    default: V9_BY_D(0); break;
  }
#undef V9_BY_D
#undef V9_LAUNCH
}
