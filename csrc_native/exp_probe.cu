// exp-path probe: isolate the softmax exponent cost on MetaX C500.
//
// Gate4's IR analysis located the M1/vendor gap: v7 emits 1005
// llvm.mxc.expadd.f32.i32 (hardware fused exp+add) while M1 emits 2408
// llvm.exp2.f32 plus 4231 llvm.mxc.mov.shfl.i32.  v7 gets expadd because it
// writes __expf(sc - m); M1 uses a hand written polynomial (exp2_fast) because
// the libdevice exp2f was measured to break the software pipeline.
//
// This probe answers two questions with no guessing:
//   1. which source form makes the compiler emit expadd?
//   2. what does each form cost per dependent exponent?
//
// Build with -DEXPV=<0..3>; the macro selects the exponent implementation.
// All variants share the same dependent chain and the same bounding floorf,
// so the difference is the exponent alone.

#include <mc_runtime.h>
#include <math.h>

#if EXPV == 0
/* Verbatim copy of the M1 polynomial (m1_kernel.cpp). */
static __device__ __forceinline__ float exp2_fast(float x) {
  if (x < -126.f) return 0.f;
  if (x > 126.f) return 3.4e38f;
  const float e = floorf(x);
  const float f = x - e;
  float p = 1.f + f * (0.69314718056f + f * (0.24022650696f + f *
             (0.05550410866f + f * (0.00961812911f + f * (0.00133335581f +
               f * 0.00015403530f)))));
  union { float f32; int i32; } sc;
  sc.i32 = ((int)e + 127) << 23;
  return p * sc.f32;
}
#define EXPV_ONE(v) exp2_fast(v)
#define EXPV_NAME "exp2_fast (M1 current)"

#elif EXPV == 1
/* Minimal change: keep the log2-domain argument, convert to natural and use
   the compiler builtin __expf (the form v7 uses). */
#define EXPV_ONE(v) __expf((v) * 0.6931471805599453f)
#define EXPV_NAME "__expf(log2arg * ln2)"

#elif EXPV == 2
/* v7's exact form: the argument is already natural-domain. */
#define EXPV_ONE(v) __expf(v)
#define EXPV_NAME "__expf(natural arg)"

#else
/* The FlashAttention-2 form, as a control. */
#define EXPV_ONE(v) __builtin_exp2f(v)
#define EXPV_NAME "__builtin_exp2f (FA2 form)"
#endif

/* Second round: find which source shape makes the compiler emit the hardware
   llvm.mxc.expadd.f32.i32 instead of a libdevice call.  v7 writes
   __expf(sc[s] - m) and gets 1005 expadd; __expf(v) alone gets llvm.exp.f32. */

__global__ void exp_chain2(const float *__restrict__ in, const float *__restrict__ m_in,
                           float *__restrict__ out, int iters, int variant) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = in[i];
  float m = m_in[i];
  float acc = 0.f;
  for (int t = 0; t < iters; ++t) {
    float v = x - floorf(x);
    float e;
    if (variant == 4) {
      e = __expf(v - m);                      /* v7's exact shape */
    } else if (variant == 5) {
      e = __expf(v * 1.4426950408889634f);    /* scaled, no subtraction */
    } else if (variant == 6) {
      e = expf(v - m);                        /* precise expf with subtraction */
    } else if (variant == 7) {
      e = __expf(v - (float)((int)m));         /* integer-valued subtraction */
    } else {
      e = __builtin_exp2f((v - m) * 1.4426950408889634f);  /* FA2 shape, explicit */
    }
    acc += e;
    x = acc - floorf(acc);
  }
  out[i] = acc;
}

extern "C" void mxfa_exp_chain2_launch(const void *in, const void *m, void *out,
                                        int n, int iters, int variant, void *stream) {
  const int threads = 128;
  const int blocks = (n + threads - 1) / threads;
  exp_chain2<<<blocks, threads, 0, (mcStream_t)stream>>>(
      (const float *)in, (const float *)m, (float *)out, iters, variant);
}

/* A dependent chain: every exponent consumes the previous result, so the
   latency is exposed instead of hidden by ILP. */
__global__ void exp_chain(const float *__restrict__ in, float *__restrict__ out,
                          int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = in[i];
  float acc = 0.f;
  for (int t = 0; t < iters; ++t) {
    float v = x - floorf(x);   /* [0,1) */
    acc += EXPV_ONE(v);
    x = acc - floorf(acc);   /* keep the chain dependent and bounded */
  }
  out[i] = acc;
}

extern "C" void mxfa_exp_chain_launch(const void *in, void *out, int n,
                                       int iters, void *stream) {
  const int threads = 128;
  const int blocks = (n + threads - 1) / threads;
  exp_chain<<<blocks, threads, 0, (mcStream_t)stream>>>(
      (const float *)in, (float *)out, iters);
}

extern "C" const char *mxfa_exp_variant_name(void) { return EXPV_NAME; }
