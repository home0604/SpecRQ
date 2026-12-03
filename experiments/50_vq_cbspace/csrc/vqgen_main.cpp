// torch binding + registry for the generated vq_gen<C> instances (experiments/50_vq_cbspace/l2.py)
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <map>
#include <string>
#include <vector>

namespace vg {
struct Args {
  const __nv_bfloat16* qkv;
  const uint8_t *kp, *vp;
  const uint8_t *kt, *vt;
  const float* invf;
  float *OP, *MP, *LP;
  int ctx, chunk, sq_r, splits, T, HKV, BH;
  float qk_scale;
};
typedef void (*LaunchFn)(const Args&, cudaStream_t);
typedef int (*AttrFn)(int*, int*, int*);
static std::map<std::string, std::pair<LaunchFn, AttrFn>>& reg() {
  static std::map<std::string, std::pair<LaunchFn, AttrFn>> m;
  return m;
}
void vg_register(const char* key, LaunchFn f, AttrFn a) { reg()[key] = {f, a}; }
}  // namespace vg

static void run(const std::string& key, torch::Tensor qkv, torch::Tensor kp, torch::Tensor vp, torch::Tensor kt,
                torch::Tensor vt, torch::Tensor invf, torch::Tensor OP, torch::Tensor MP, torch::Tensor LP, int64_t ctx,
                int64_t chunk, double qk_scale, int64_t splits, int64_t T, int64_t HKV, int64_t BH) {
  auto it = vg::reg().find(key);
  TORCH_CHECK(it != vg::reg().end(), "vqgen: unknown config ", key);
  vg::Args a;
  a.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  a.kp = kp.data_ptr<uint8_t>();
  a.vp = vp.data_ptr<uint8_t>();
  a.kt = kt.data_ptr<uint8_t>();
  a.vt = vt.data_ptr<uint8_t>();
  a.invf = invf.data_ptr<float>();
  a.OP = OP.data_ptr<float>();
  a.MP = MP.data_ptr<float>();
  a.LP = LP.data_ptr<float>();
  a.ctx = (int)ctx;
  a.chunk = (int)chunk;
  a.sq_r = (int)qkv.stride(0);
  a.splits = (int)splits;
  a.T = (int)T;
  a.HKV = (int)HKV;
  a.BH = (int)BH;
  a.qk_scale = (float)qk_scale;
  it->second.first(a, c10::cuda::getCurrentCUDAStream());
}
static std::vector<int64_t> attr(const std::string& key) {
  auto it = vg::reg().find(key);
  TORCH_CHECK(it != vg::reg().end(), "vqgen: unknown config ", key);
  int r = 0, s = 0, l = 0;
  int e = it->second.second(&r, &s, &l);
  return {r, s, e, l};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run);
  m.def("attr", &attr);
}
