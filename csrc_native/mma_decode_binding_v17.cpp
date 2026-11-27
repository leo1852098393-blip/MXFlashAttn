// mma decode binding, v17: the decode of v16 with a merge that takes more
// than sixty four splits.
//
// The binding of v16 is frozen: it is the binding of the measured champion
// and the shared object it builds is part of the published evidence.  This
// binding is a separate translation unit so that the champion stays
// reproducible, and it changes one thing: a number of splits above sixty
// four goes to the merge of v8, because the merge of v7 keeps the maxima and
// the sums of the splits in sixty four shared floats and would drop the rest.
//
// Everything else is the binding of v16.
#include <torch/extension.h>
#include <stdexcept>

#ifndef MXFA_SINGLE_BUFFER
#define MXFA_SINGLE_BUFFER 0
#endif

/* The branch-free staging path (MXFA_V10_NOPRED) addresses the KV cache with
 * the two page ids of the key tile, so a key tile never crosses more than two
 * pages.  A tile holds 16 keys, which means the path is only valid for pages
 * of at least 16 keys. */
#ifndef MXFA_V10_NOPRED
#define MXFA_V10_NOPRED 0
#endif

/* The first number of splits that the merge of v7 cannot take. */
#ifndef MXFA_COMBINE_V8_MIN_SPLITS
#define MXFA_COMBINE_V8_MIN_SPLITS 65
#endif

extern "C" void mma_decode_dispatch(const void *Q, const void *K, const void *V,
                                     void *O, int B, int S, int Hq, int Hkv,
                                     int D, int gq, float scale, int stage,
                                     const void *block_table, const void *seqlens,
                                     int page_size, int bt_stride,
                                     int split_id, int num_splits,
                                     const void *o_scratch, const void *lse_scratch,
                                     void *stream);

extern "C" void mma_combine_run(const void *o_scratch, const void *lse_scratch,
                                void *O, int B, int Hkv, int GQ, int D,
                                int num_splits, void *stream);

extern "C" void mma_combine_v8_run(const void *o_scratch,
                                   const void *lse_scratch, void *O,
                                   int B, int Hkv, int GQ, int D,
                                   int num_splits, void *stream);

extern "C" int mxfa_v4_occupancy(int nwarp, int stage, int *out);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mxmmadec) {
  mxmmadec.def("decode", [](int64_t Q, int64_t K, int64_t V, int64_t O,
                            int64_t B, int64_t S, int64_t Hq, int64_t Hkv,
                            int64_t D, int64_t gq, double scale, int64_t stage,
                            int64_t block_table, int64_t seqlens,
                            int64_t page_size, int64_t bt_stride,
                            int64_t split_id, int64_t num_splits,
                            int64_t o_scratch, int64_t lse_scratch,
                            int64_t stream) {
    if (num_splits > 1 && (o_scratch == 0 || lse_scratch == 0)) {
      throw std::runtime_error(
          "num_splits > 1 needs the partial-result scratch buffers");
    }
#if MXFA_V10_NOPRED
    if (page_size < 16) {
      throw std::runtime_error(
          "this build uses the branch-free staging path and needs a page size "
          "of at least 16 keys");
    }
#endif
    mma_decode_dispatch((const void *)Q, (const void *)K, (const void *)V,
                        (void *)O, (int)B, (int)S, (int)Hq, (int)Hkv,
                        (int)D, (int)gq, (float)scale, (int)stage,
                        (const void *)block_table, (const void *)seqlens,
                        (int)page_size, (int)bt_stride, (int)split_id,
                        (int)num_splits, (const void *)o_scratch,
                        (const void *)lse_scratch, (void *)stream);
  });
  mxmmadec.def("combine", [](int64_t o_scratch, int64_t lse_scratch, int64_t O,
                             int64_t B, int64_t Hkv, int64_t GQ, int64_t D,
                             int64_t num_splits, int64_t stream) {
    if (num_splits < 1) {
      throw std::runtime_error("num_splits must be at least 1");
    }
    if (num_splits >= MXFA_COMBINE_V8_MIN_SPLITS) {
      /* above sixty four splits the merge of v7 would drop the splits it
       * cannot stage, so the merge of v8 takes them */
      mma_combine_v8_run((const void *)o_scratch, (const void *)lse_scratch,
                         (void *)O, (int)B, (int)Hkv, (int)GQ, (int)D,
                         (int)num_splits, (void *)stream);
      return;
    }
    mma_combine_run((const void *)o_scratch, (const void *)lse_scratch,
                    (void *)O, (int)B, (int)Hkv, (int)GQ, (int)D, (int)num_splits,
                    (void *)stream);
  });
  mxmmadec.def("occupancy_probe", [](int64_t nwarp, int64_t stage) {
    int out[4] = {-1, 0, 0, -1};
    mxfa_v4_occupancy((int)nwarp, (int)stage, out);
    return std::vector<int64_t>{out[0], out[1], out[2], out[3]};
  }, "resident CTAs per PEU, threads per CTA, dynamic shared bytes, error code");
}
