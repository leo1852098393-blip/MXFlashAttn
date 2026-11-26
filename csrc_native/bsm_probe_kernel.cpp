/*
 * Research-only probe for the MACA bulk shared-memory copy primitive.
 *
 * The v3 decode kernel produced NaN whenever the KV tiles were staged with
 * `__builtin_mxc_ldg_b128_bsm_predicator`.  The instruction itself is known to
 * work (the in-house M1 kernel reaches 1052-1090 GB/s with it), so the fault
 * had to be in the way the primitive was used.  Two properties of the
 * primitive decide the whole design of a cp.async decode kernel, and both were
 * guesses until this probe measured them on the device:
 *
 *   A. what does a copy with a false predicate leave in shared memory?
 *      Zero, the previous content, or nothing at all?  A decode kernel masks
 *      the keys past the end of the sequence, so a copy that leaves garbage
 *      behind turns into 0 * garbage = NaN inside the PV MMA.
 *
 *   B. what does `__builtin_mxc_arrive_gvmcnt(N)` actually wait for?
 *      "at most N copies still outstanding" (the GCN vgmcnt reading) or
 *      "everything that is still in flight"?  The two give completely
 *      different pipeline depths, and the v3 constant (NLD * (2 * NS - 1))
 *      is only correct under the first reading and only when every iteration
 *      issues exactly the same number of copies.
 *
 * The kernel reports the clock64() cost of the issue phase, of the wait
 * phase and of the read-back phase, so a selective wait and a draining wait
 * can be told apart even when the copies finish at nearly the same time.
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

#define PROBE_THREADS 64

/* ---- A: the effect of the copy predicate ------------------------------- */
/*
 * Every thread owns one 16-byte slot.  The slot is filled with a sentinel
 * first, then a copy is issued with a true and with a false predicate, and
 * the slot is read back after the copies have been drained.
 */
__global__ void predfill_kernel(const uint32_t *__restrict__ gmem, uint32_t *__restrict__ out) {
  __shared__ uint32_t s_true[PROBE_THREADS * 4];
  __shared__ uint32_t s_false[PROBE_THREADS * 4];
  const int t = threadIdx.x;
#pragma unroll
  for (int i = 0; i < PROBE_THREADS * 4; i += PROBE_THREADS) {
    s_true[i] = 0x5A5A5A5Au;
    s_false[i] = 0x5A5A5A5Au;
  }
  __builtin_mxc_barrier_inst();

  bsm128(s_true + t * 4, gmem + t * 4, true);
  bsm128(s_false + t * 4, gmem + t * 4, false);

  __builtin_mxc_arrive_gvmcnt(0);
  __builtin_mxc_barrier_inst();

  for (int i = t; i < PROBE_THREADS * 4; i += PROBE_THREADS) {
    out[i] = s_true[i];
    out[PROBE_THREADS * 4 + i] = s_false[i];
  }
}

/* ---- B: the meaning of arrive_gvmcnt(N) -------------------------------- */
/*
 * Each thread issues G copies, one per instruction, into its own slot.  The
 * sources are 4 MB apart so that no copy can be served from L2 and the
 * copies really are in flight when the wait is reached.  After
 * arrive_gvmcnt(N) the slots are read back and the observed word is reported;
 * the host compares it against the word the copy was supposed to deliver.
 *
 * Because every thread reads back its own slot, the result does not depend on
 * whether the counter is per thread or per warp: a per-warp counter is the
 * stricter of the two and shows up as "more slots still wrong".
 *
 * WAITN < 0 skips the wait entirely and is the control: without a wait the
 * slots are read while the copies are still in flight.
 */
template <int WAITN, int G>
__global__ void waitscan_kernel(const uint32_t *__restrict__ gmem, uint32_t *__restrict__ out,
                                unsigned long long *__restrict__ out_t, int stride_words) {
  extern __shared__ uint32_t sm[];
  const int t = threadIdx.x;
  const uint32_t *base = gmem + (size_t)t * 4;
  const long long t_issue0 = clock64();
  for (int j = 0; j < G; ++j) {
    const uint32_t *src = base + (size_t)j * stride_words;
    bsm128(sm + (size_t)j * PROBE_THREADS * 4 + t * 4, src, true);
  }
  const long long t_issue1 = clock64();
  if constexpr (WAITN >= 0) {
    __builtin_mxc_arrive_gvmcnt(WAITN);
  }
  const long long t_wait1 = clock64();
  __builtin_mxc_barrier_inst();
  for (int j = 0; j < G; ++j) {
    const uint32_t *dst = sm + (size_t)j * PROBE_THREADS * 4 + t * 4;
    out[(size_t)j * PROBE_THREADS + t] = dst[0];
  }
  const long long t_read1 = clock64();
  if (t == 0) {
    out_t[0] = (unsigned long long)(t_issue1 - t_issue0);
    out_t[1] = (unsigned long long)(t_wait1 - t_issue1);
    out_t[2] = (unsigned long long)(t_read1 - t_wait1);
  }
}

/* ---- C: does a masked copy still consume a counter slot? --------------- */
/*
 * Same shape as B, but every second copy is issued with a false predicate.
 * If a false predicate consumes a counter slot, the wait has to reach further
 * back to let the real copies land; if it does not, the real copies land
 * earlier than the "at most N outstanding" reading predicts.
 */
template <int WAITN, int G>
__global__ void waitscan_masked_kernel(const uint32_t *__restrict__ gmem, uint32_t *__restrict__ out,
                                       unsigned long long *__restrict__ out_t, int stride_words) {
  extern __shared__ uint32_t sm[];
  const int t = threadIdx.x;
  const uint32_t *base = gmem + (size_t)t * 4;
  const long long t_issue0 = clock64();
  for (int j = 0; j < G; ++j) {
    const uint32_t *src = base + (size_t)j * stride_words;
    const bool pred = ((j & 1) == 0);
    bsm128(sm + (size_t)j * PROBE_THREADS * 4 + t * 4, src, pred);
  }
  const long long t_issue1 = clock64();
  if constexpr (WAITN >= 0) {
    __builtin_mxc_arrive_gvmcnt(WAITN);
  }
  const long long t_wait1 = clock64();
  __builtin_mxc_barrier_inst();
  for (int j = 0; j < G; ++j) {
    const uint32_t *dst = sm + (size_t)j * PROBE_THREADS * 4 + t * 4;
    out[(size_t)j * PROBE_THREADS + t] = dst[0];
  }
  const long long t_read1 = clock64();
  if (t == 0) {
    out_t[0] = (unsigned long long)(t_issue1 - t_issue0);
    out_t[1] = (unsigned long long)(t_wait1 - t_issue1);
    out_t[2] = (unsigned long long)(t_read1 - t_wait1);
  }
}

extern "C" void bsm_probe_predfill(const void *gmem, void *out, int grid, void *stream) {
  predfill_kernel<<<grid, PROBE_THREADS, 0, (mcStream_t)stream>>>((const uint32_t *)gmem,
                                                                   (uint32_t *)out);
}

#define PROBE_G 32
#define PROBE_STRIDE_WORDS (1 << 20)

#define WAIT_CASES(X)                                                                        \
  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)     \
  X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(24) X(25) X(26) X(27) X(28) X(29)       \
  X(30) X(31) X(32)

extern "C" void bsm_probe_waitscan(const void *gmem, void *out, void *out_t, int waitn, int grid,
                                   void *stream) {
  const size_t smem = (size_t)PROBE_G * PROBE_THREADS * 4 * sizeof(uint32_t);
  switch (waitn) {
#define PROBE_CASE(N)                                                                        \
  case N:                                                                                    \
    waitscan_kernel<N, PROBE_G><<<grid, PROBE_THREADS, smem, (mcStream_t)stream>>>(          \
        (const uint32_t *)gmem, (uint32_t *)out, (unsigned long long *)out_t,                \
        PROBE_STRIDE_WORDS);                                                                 \
    break;
    WAIT_CASES(PROBE_CASE)
#undef PROBE_CASE
    default: break;
  }
}

extern "C" void bsm_probe_waitscan_masked(const void *gmem, void *out, void *out_t, int waitn,
                                           int grid, void *stream) {
  const size_t smem = (size_t)PROBE_G * PROBE_THREADS * 4 * sizeof(uint32_t);
  switch (waitn) {
#define PROBE_CASE(N)                                                                        \
  case N:                                                                                    \
    waitscan_masked_kernel<N, PROBE_G><<<grid, PROBE_THREADS, smem, (mcStream_t)stream>>>(   \
        (const uint32_t *)gmem, (uint32_t *)out, (unsigned long long *)out_t,                \
        PROBE_STRIDE_WORDS);                                                                 \
    break;
    WAIT_CASES(PROBE_CASE)
#undef PROBE_CASE
    default: break;
  }
}
