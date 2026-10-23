/**
 * shfl_probe.cpp — what do MACA's warp shuffles actually do across 16-lane groups?
 *
 * The MMA accumulator layout puts the four threads that share a query head at
 * lanes {c, c+16, c+32, c+48}.  A softmax that needs one shared maximum per
 * query therefore needs a reduction across 16-lane groups.  MACA exposes
 * __shfl_{xor,up,down,sync}_16 for the 16-lane group and __shfl_xor_sync with
 * a 64-bit mask; this probe reports what each one actually exchanges.
 */
#include <mc_runtime.h>
#include <stdint.h>

__global__ void shfl_probe_kernel(float *out) {
  const int t = threadIdx.x;              /* 0..63 */
  const float x = (float)t;
  out[t * 6 + 0] = __shfl_xor_sync((unsigned long long)-1, x, 16);
  out[t * 6 + 1] = __shfl_xor_sync((unsigned long long)-1, x, 32);
  out[t * 6 + 2] = __shfl_up_sync_16((unsigned long long)-1, x, 1);
  out[t * 6 + 3] = __shfl_down_sync_16((unsigned long long)-1, x, 1);
  out[t * 6 + 4] = __shfl_sync_16((unsigned long long)-1, x, 3);
  const int lane = t & 15;
  out[t * 6 + 5] = __shfl_sync_16((unsigned long long)-1, x, lane ^ 8);
}

extern "C" void shfl_probe_run(void *out, void *stream) {
  shfl_probe_kernel<<<1, 64, 0, (mcStream_t)stream>>>((float *)out);
}
