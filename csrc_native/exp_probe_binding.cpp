// pybind11 binding for the exp-path probe.
#include <torch/extension.h>
#include <cstdlib>
#include <string>

extern "C" void mxfa_exp_chain_launch(const void *in, void *out, int n,
                                       int iters, void *stream);
extern "C" const char *mxfa_exp_variant_name(void);
extern "C" void mxfa_exp_chain2_launch(const void *in, const void *m, void *out,
                                        int n, int iters, int variant, void *stream);

static torch::Tensor exp_chain(at::Tensor in, int64_t iters, int64_t stream) {
  TORCH_CHECK(in.is_cuda() && in.scalar_type() == at::kFloat && in.is_contiguous(),
              "in must be a contiguous float cuda tensor");
  int64_t n = in.numel();
  auto out = at::empty_like(in);
  mxfa_exp_chain_launch(in.data_ptr(), out.data_ptr(), (int)n, (int)iters,
                        (void *)stream);
  return out;
}

static torch::Tensor exp_chain2(at::Tensor in, at::Tensor m, int64_t iters,
                                int64_t variant, int64_t stream) {
  TORCH_CHECK(in.is_cuda() && in.scalar_type() == at::kFloat && in.is_contiguous(),
              "in must be a contiguous float cuda tensor");
  TORCH_CHECK(m.is_cuda() && m.scalar_type() == at::kFloat && m.is_contiguous(),
              "m must be a contiguous float cuda tensor");
  int64_t n = in.numel();
  auto out = at::empty_like(in);
  mxfa_exp_chain2_launch(in.data_ptr(), m.data_ptr(), out.data_ptr(), (int)n,
                         (int)iters, (int)variant, (void *)stream);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("exp_chain2", &exp_chain2, "dependent exponent chain, second round");
  m.def("exp_chain", &exp_chain, "dependent exponent chain");
  m.def("variant_name", []() { return std::string(mxfa_exp_variant_name()); });
}
