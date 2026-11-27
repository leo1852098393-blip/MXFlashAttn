// probe binding: mxloadprobe
#include <torch/extension.h>

extern "C" void probe_load_pipeline_run(const void *K, const void *V,
                                        const void *block_table,
                                        const void *seqlens, void *sink, int B,
                                        int S, int Hkv, int page_size,
                                        int bt_stride, int num_splits,
                                        int depth, int nwarp, int smem_bytes,
                                        void *stream);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", [](int64_t K, int64_t V, int64_t block_table, int64_t seqlens,
                  int64_t sink, int64_t B, int64_t S, int64_t Hkv,
                  int64_t page_size, int64_t bt_stride, int64_t splits,
                  int64_t depth, int64_t nwarp, int64_t smem_bytes,
                  int64_t stream) {
    probe_load_pipeline_run(
        (const void *)K, (const void *)V, (const void *)block_table,
        (const void *)seqlens, (void *)sink, (int)B, (int)S, (int)Hkv,
        (int)page_size, (int)bt_stride, (int)splits, (int)depth, (int)nwarp,
        (int)smem_bytes, (void *)stream);
  });
}
