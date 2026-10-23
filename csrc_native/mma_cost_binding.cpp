// mma cost model binding
#include <torch/extension.h>

extern "C" void mma_cost_run(int kind, float *out, int iters, int blocks,
                              void *stream, int smem_bytes);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mxmmacost) {
  mxmmacost.def("run", [](int64_t kind, int64_t out_ptr, int64_t iters,
                          int64_t blocks, int64_t stream, int64_t smem) {
    mma_cost_run((int)kind, (float *)out_ptr, (int)iters, (int)blocks,
                 (void *)stream, (int)smem);
  });
}
