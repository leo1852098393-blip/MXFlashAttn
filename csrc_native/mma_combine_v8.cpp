/**
 * The split merge above sixty four splits.
 *
 * The law of the CTA count (section 4.12.3 of the ceiling document) says that
 * the bandwidth of the decode depends on the number of CTAs and on nothing
 * else: one request with 64 splits and eight requests with 8 splits are both
 * 512 CTAs and they measure 1133 and 1162 GB/s.  The vendor reaches its
 * 1488 GB/s at about 2048 CTAs, and at one request that means 256 splits.
 *
 * The merge of v7 cannot go there.  It keeps the maxima and the sums of the
 * splits in sixty four shared floats and gives one split to each lane, so a
 * number of splits above sixty four silently drops the rest: the result
 * would be wrong, and wrong in a way that a quality gate against the vendor
 * catches only when the dropped splits carry a weight.
 *
 * v8 gives every lane the splits {lane, lane + 64, lane + 128, ...} and
 * stages every split, indexed by the split, in the same shared arrays that
 * the reduction below already reads.  The change is the staging loop and the
 * size of the two arrays; the order of the arithmetic is the order of v7,
 * so for sixty four splits or fewer the two are bit for bit the same result.
 *
 * The arithmetic of the reduction is unchanged and it is unchanged on purpose:
 *
 *   * the maxima and the sums of the splits are in the log2 domain, the
 *     maximum of the group is M, and the weight of a split is
 *     2^(m_split - M);
 *   * warp w of the CTA owns the splits {w, w + WARPS, w + 2*WARPS, ...},
 *     so the partials of one group are read by one warp each and the CTAs
 *     are independent;
 *   * the partial sums of the warps are added in the order of the warp
 *     number and the sum of the sums is added in the same order.
 *
 * The split count is a compile time constant for the counts that matter, so
 * the loop over the splits is unrolled and the loads of the partials are in
 * flight at the same time.
 */
#include <mc_runtime.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#ifndef MXFA_NATIVE_HALF_CONVERT
#define MXFA_NATIVE_HALF_CONVERT 1
#endif

#if MXFA_NATIVE_HALF_CONVERT
#include <common/maca_fp16.h>
#endif

#ifndef MXFA_COMBINE_V8_WARPS
#define MXFA_COMBINE_V8_WARPS 8
#endif

/* The largest number of splits the merge takes.  A CTA of the decode kernel
 * has one CTA per (batch, kv head, split), so 256 splits at one request is
 * 2048 CTAs, which is the number of CTAs the bandwidth curve needs. */
#ifndef MXFA_COMBINE_V8_MAX_SPLITS
#define MXFA_COMBINE_V8_MAX_SPLITS 256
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
  return (unsigned short)(sign | ((unsigned int)(e & 0x1F) << 10) |
                          (man >> 13));
#endif
}

/* The merge of v8.
 *
 * One CTA per (batch, kv head, query head) group, and the WARPS warps of the
 * CTA share the splits of that group.  The group index is the block index,
 * so the grid is the number of groups.
 */
template <int STATIC_SPLITS, int WARPS, int D>
__global__ void mma_combine_v8_kernel(const float *__restrict__ op,
                                       const float *__restrict__ lp,
                                       uint16_t *__restrict__ out,
                                       int B, int Hkv, int GQ, int HD,
                                       int num_splits) {
  constexpr int DPT = (D + 63) / 64;
  constexpr int MAX_SPLITS =
      (STATIC_SPLITS > 0) ? STATIC_SPLITS : MXFA_COMBINE_V8_MAX_SPLITS;
  /* the splits one lane owns */
  constexpr int SPL = (MAX_SPLITS + 63) / 64;

  __shared__ float s_m[MAX_SPLITS];               /* the split maxima */
  __shared__ float s_l[MAX_SPLITS];               /* the split sums */
  __shared__ float s_acc[WARPS][DPT * 64];        /* the partial sums */
  __shared__ float s_wl[WARPS];                   /* the partial sums of the sums */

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
   * time. */
  if constexpr (STATIC_SPLITS > 0 && (STATIC_SPLITS % WARPS) == 0) {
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

  /* The final sum.  The elements of the group are walked in steps of the
   * block size instead of one element per thread. */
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

/* The launcher.  The number of splits and the head dimension are compile
 * time constants for the counts that matter, so the loop over the splits of
 * the kernel is unrolled. */
extern "C" void mma_combine_v8_run(const void *o_scratch,
                                   const void *lse_scratch, void *O,
                                   int B, int Hkv, int GQ, int D,
                                   int num_splits, void *stream) {
  const int groups = B * Hkv * GQ;
  if (groups <= 0) return;
  if (num_splits < 1) return;
  if (num_splits > MXFA_COMBINE_V8_MAX_SPLITS) return;
  const int threads = 64 * MXFA_COMBINE_V8_WARPS;

#define V8_LAUNCH(NS, DD)                                                  \
  mma_combine_v8_kernel<NS, MXFA_COMBINE_V8_WARPS, DD>                      \
      <<<groups, threads, 0, (mcStream_t)stream>>>(                        \
          (const float *)o_scratch, (const float *)lse_scratch,            \
          (uint16_t *)O, B, Hkv, GQ, DD, num_splits)

#define V8_BY_D(NS)                                                        \
  do {                                                                     \
    switch (D) {                                                           \
      case 64: V8_LAUNCH(NS, 64); break;                                   \
      case 128: V8_LAUNCH(NS, 128); break;                                 \
      case 256: V8_LAUNCH(NS, 256); break;                                 \
      default: return;                                                     \
    }                                                                      \
  } while (0)

  switch (num_splits) {
    case 1: V8_BY_D(1); break;
    case 2: V8_BY_D(2); break;
    case 4: V8_BY_D(4); break;
    case 8: V8_BY_D(8); break;
    case 16: V8_BY_D(16); break;
    case 32: V8_BY_D(32); break;
    case 64: V8_BY_D(64); break;
    case 128: V8_BY_D(128); break;
    case 256: V8_BY_D(256); break;
    default: V8_BY_D(0); break;
  }
#undef V8_BY_D
#undef V8_LAUNCH
}
