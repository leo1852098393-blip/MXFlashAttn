// M1 probe binding
#include <torch/extension.h>

extern "C" void mma1_probe_run(const void *X, const void *Y, void *D, void *stream);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mxmma1) {
  mxmma1.def("probe", [](int64_t X, int64_t Y, int64_t D, int64_t stream) {
    mma1_probe_run((const void *)X, (const void *)Y, (void *)D, (void *)stream);
  });
}
