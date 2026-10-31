/*
 * Research-only runtime resource probe for the frozen v1.6 W4 candidate.
 *
 * This translation unit includes the kernel source with the exact candidate
 * compile-time settings, then exposes MACA Runtime function attributes and
 * occupancy through a small C ABI. It is not linked into MXFlashAttn runtime.
 */
#define MXFA_NWARP 4
#define MXFA_SINGLE_BUFFER 1
#define MXFA_V_TRANSPOSE 0
#define MXFA_NATIVE_HALF_CONVERT 1
#define MXFA_WARP_BARRIER 1

#include "mma_decode_kernel.cpp"

enum ResourceField {
  kAttributeStatus = 0,
  kOccupancyStatus,
  kActiveBlocksPerMultiprocessor,
  kBlockThreads,
  kDynamicSharedBytes,
  kBinaryVersion,
  kConstBytes,
  kLocalBytes,
  kMaxDynamicSharedBytes,
  kMaxThreadsPerBlock,
  kRegistersPerThread,
  kPreferredSharedCarveout,
  kPtxVersion,
  kStaticSharedBytes,
  kNwarp,
  kResourceFieldCount,
};

template <int GQ>
static int query_candidate_resources(long long *values, size_t count) {
  if (values == nullptr || count < kResourceFieldCount) return -2;

  constexpr int D = 128;
  constexpr int STRIDE = D + 16;
  constexpr int V_STRIDE = STRIDE;
  constexpr int V_ROWS = 16;
  constexpr int BUFFER_COUNT = 1;
  constexpr int BLOCK_THREADS = 64 * MXFA_NWARP;
  constexpr size_t DYNAMIC_SHARED_BYTES =
      (BUFFER_COUNT * MXFA_NWARP * 16 * STRIDE
       + BUFFER_COUNT * MXFA_NWARP * V_ROWS * V_STRIDE
       + 16 * STRIDE)
      * sizeof(uint16_t);

  mcFuncAttributes attributes{};
  const void *kernel = reinterpret_cast<const void *>(
      mma_decode_kernel<D, GQ, 5, MXFA_NWARP>);
  const mcError_t attribute_status =
      mcFuncGetAttributes(&attributes, kernel);
  int active_blocks = -1;
  const mcError_t occupancy_status =
      mcOccupancyMaxActiveBlocksPerMultiprocessor(
          &active_blocks,
          kernel,
          BLOCK_THREADS,
          DYNAMIC_SHARED_BYTES);

  values[kAttributeStatus] = (long long)attribute_status;
  values[kOccupancyStatus] = (long long)occupancy_status;
  values[kActiveBlocksPerMultiprocessor] = (long long)active_blocks;
  values[kBlockThreads] = (long long)BLOCK_THREADS;
  values[kDynamicSharedBytes] = (long long)DYNAMIC_SHARED_BYTES;
  values[kBinaryVersion] = (long long)attributes.binaryVersion;
  values[kConstBytes] = (long long)attributes.constSizeBytes;
  values[kLocalBytes] = (long long)attributes.localSizeBytes;
  values[kMaxDynamicSharedBytes] =
      (long long)attributes.maxDynamicSharedSizeBytes;
  values[kMaxThreadsPerBlock] = (long long)attributes.maxThreadsPerBlock;
  values[kRegistersPerThread] = (long long)attributes.numRegs;
  values[kPreferredSharedCarveout] =
      (long long)attributes.preferredShmemCarveout;
  values[kPtxVersion] = (long long)attributes.ptxVersion;
  values[kStaticSharedBytes] = (long long)attributes.sharedSizeBytes;
  values[kNwarp] = (long long)MXFA_NWARP;

  return (attribute_status == mcSuccess && occupancy_status == mcSuccess)
      ? 0
      : 1;
}

extern "C" int mxfa_query_mma_resources(
    int gq,
    long long *values,
    size_t count) {
  switch (gq) {
    case 4:
      return query_candidate_resources<4>(values, count);
    case 8:
      return query_candidate_resources<8>(values, count);
    default:
      return -1;
  }
}
