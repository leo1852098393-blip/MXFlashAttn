#include <torch/extension.h>
extern "C" void shfl_probe_run(void *out, void *stream);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mxshflprobe) {
  mxshflprobe.def("probe", [](int64_t out, int64_t stream) {
    shfl_probe_run((void *)out, (void *)stream);
  });
}
