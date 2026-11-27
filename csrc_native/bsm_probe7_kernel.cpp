/*
 * Research-only probe #7: the 8-byte bulk copy.
 *
 * Probe #3 measured the 16-byte bulk copy: one instruction writes one
 * contiguous 1024 byte block starting at the destination of lane 0, and the
 * per-lane source addresses are honoured.  That 16-byte granularity is what
 * makes a conflict-free MMA fragment gather impossible: the shared tile unit
 * is 16 bytes = 4 words, so sixteen lanes that read eight bytes each can only
 * ever reach eight distinct word positions inside a row (a two-way conflict).
 *
 * The 8-byte copy is the one that would allow a four-halves (eight byte)
 * granule, which is exactly the granularity the 16x16 MMA fragment needs:
 * the thread reads the four consecutive contraction elements of one key.
 *
 * This probe answers three questions for the 8-byte copy:
 *   1. how many bytes does one instruction write, and where?
 *   2. does a false predicate zero the destination?
 *   3. do consecutive instructions write consecutive blocks?
 */
#include <mc_runtime.h>
#include <stdint.h>

typedef __NATIVE_VECTOR__(2, unsigned int) V2U;

/* mode 0: one instruction, 64 lanes x 8 bytes, base = lane 0's destination
 * mode 1: one instruction, lane 3 carries a false predicate
 * mode 2: four instructions, bases base + j*1024
 */
__global__ void landing64_kernel(const uint32_t *__restrict__ gmem,
                                 uint32_t *__restrict__ dump, int dump_words, int mode) {
  extern __shared__ uint32_t sm[];
  const int t = threadIdx.x;
  const int lane = t % 64;

  for (int i = t; i < dump_words; i += 64) sm[i] = 0xDEADBEEFu;
  __builtin_mxc_barrier_inst();

  const uint32_t *src = gmem + (size_t)lane * 2;

  if (mode == 2) {
    for (int j = 0; j < 4; ++j) {
      __builtin_mxc_ldg_b64_bsm_predicator(
          (V2U *)((char *)sm + (size_t)j * 1024 + (size_t)lane * 8), (V2U *)src, 0, true, true,
          false, true, true, 1, MACA_ICMP_EQ);
    }
  } else {
    bool pred = (mode == 1) ? (lane != 3) : true;
    __builtin_mxc_ldg_b64_bsm_predicator((V2U *)((char *)sm + (size_t)lane * 8), (V2U *)src, 0,
                                        true, true, false, true, pred, 1, MACA_ICMP_EQ);
  }

  __builtin_mxc_arrive_gvmcnt(0);
  __builtin_mxc_barrier_inst();

  for (int i = t; i < dump_words; i += 64) dump[i] = sm[i];
}

extern "C" void bsm_probe_landing64(const void *gmem, void *dump, int grid, int mode, void *stream) {
  const size_t smem = 4096;
  landing64_kernel<<<grid, 64, smem, (mcStream_t)stream>>>(
      (const uint32_t *)gmem, (uint32_t *)dump, 4096 / 4, mode);
}
