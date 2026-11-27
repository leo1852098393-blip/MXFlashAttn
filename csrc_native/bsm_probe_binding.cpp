// probe binding: mxbsmprobe
#include <torch/extension.h>

extern "C" void bsm_probe_predfill(const void *gmem, void *out, int grid, void *stream);
extern "C" void bsm_probe_waitscan(const void *gmem, void *out, void *out_t, int waitn, int grid,
                                   void *stream);
extern "C" void bsm_probe_waitscan_masked(const void *gmem, void *out, void *out_t, int waitn,
                                           int grid, void *stream);
extern "C" void bsm_probe_pattern(const void *gmem, void *out, int pattern, int warps, int grid,
                                  void *stream);
extern "C" void bsm_probe_landing(const void *gmem, void *dump, int grid, void *stream);
extern "C" void bsm_probe_multi(const void *gmem, void *dump, int g, int mode, int grid,
                                 void *stream);
extern "C" void bsm_probe_mixed(const void *gmem, void *out, int grid, void *stream);
extern "C" void bsm_probe_copybench(const void *gmem, void *out, int pattern, int warps,
                                     long long iters, int grid, void *stream);
extern "C" void bsm_probe_landing64(const void *gmem, void *dump, int grid, int mode, void *stream);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("predfill", [](int64_t gmem, int64_t out, int grid, int64_t stream) {
    bsm_probe_predfill((const void *)gmem, (void *)out, grid, (void *)stream);
  });
  m.def("waitscan", [](int64_t gmem, int64_t out, int64_t out_t, int waitn, int grid, int64_t stream) {
    bsm_probe_waitscan((const void *)gmem, (void *)out, (void *)out_t, waitn, grid, (void *)stream);
  });
  m.def("waitscan_masked", [](int64_t gmem, int64_t out, int64_t out_t, int waitn, int grid,
                              int64_t stream) {
    bsm_probe_waitscan_masked((const void *)gmem, (void *)out, (void *)out_t, waitn, grid,
                               (void *)stream);
  });
  m.def("pattern", [](int64_t gmem, int64_t out, int pattern, int warps, int grid, int64_t stream) {
    bsm_probe_pattern((const void *)gmem, (void *)out, pattern, warps, grid, (void *)stream);
  });
  m.def("landing", [](int64_t gmem, int64_t dump, int grid, int64_t stream) {
    bsm_probe_landing((const void *)gmem, (void *)dump, grid, (void *)stream);
  });
  m.def("multi", [](int64_t gmem, int64_t dump, int g, int mode, int grid, int64_t stream) {
    bsm_probe_multi((const void *)gmem, (void *)dump, g, mode, grid, (void *)stream);
  });
  m.def("mixed", [](int64_t gmem, int64_t out, int grid, int64_t stream) {
    bsm_probe_mixed((const void *)gmem, (void *)out, grid, (void *)stream);
  });
  m.def("copybench", [](int64_t gmem, int64_t out, int pattern, int warps, int64_t iters, int grid,
                         int64_t stream) {
    bsm_probe_copybench((const void *)gmem, (void *)out, pattern, warps, iters, grid, (void *)stream);
  });
  m.def("landing64", [](int64_t gmem, int64_t dump, int64_t grid, int64_t mode, int64_t stream) {
    bsm_probe_landing64((const void *)gmem, (void *)dump, grid, mode, (void *)stream);
  });
}
