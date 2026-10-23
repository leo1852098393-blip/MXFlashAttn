// mma decode binding
#include <torch/extension.h>

extern "C" void mma_decode_dispatch(const void *Q, const void *K, const void *V,
                                     void *O, int B, int S, int Hq, int Hkv,
                                     int D, int gq, float scale, int stage,
                                     const void *block_table, const void *seqlens,
                                     int page_size, int bt_stride, void *stream);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mxmmadec) {
  mxmmadec.def("decode", [](int64_t Q, int64_t K, int64_t V, int64_t O,
                            int64_t B, int64_t S, int64_t Hq, int64_t Hkv,
                            int64_t D, int64_t gq, double scale, int64_t stage,
                            int64_t block_table, int64_t seqlens,
                            int64_t page_size, int64_t bt_stride, int64_t stream) {
    mma_decode_dispatch((const void *)Q, (const void *)K, (const void *)V,
                        (void *)O, (int)B, (int)S, (int)Hq, (int)Hkv,
                        (int)D, (int)gq, (float)scale, (int)stage,
                        (const void *)block_table, (const void *)seqlens,
                        (int)page_size, (int)bt_stride, (void *)stream);
  });
}
