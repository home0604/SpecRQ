// torch binding + registry for the generated vg4::vq4<C> instances (experiments/50_vq_cbspace/l4.py)
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <map>
#include <string>
#include <vector>

namespace vg4 {
struct Args {
  const __nv_bfloat16* qkv;
  const uint8_t *kp, *vp;
  const uint8_t *kt, *vt;
  const float* invf;
  float *OP, *MP, *LP;
  const float *SDK, *MUK, *SDV, *MUV;
  const __half *MBK, *MBV;
  void* out;
  int* cnt;
  int ctx, chunk, sq_r, splits, T, HKV, BH, out_f32;
  float qk_scale;
  const float* CBS;
  const int *QPOS, *LO, *HI;  // RG (e2e): per-sequence query position / VQ range; = vqgen_l4.cuh Args
  int SPT, OFF;
};
typedef void (*LaunchFn)(const Args&, cudaStream_t);
typedef int (*AttrFn)(int*, int*, int*);
static std::map<std::string, std::pair<LaunchFn, AttrFn>>& reg() {
  static std::map<std::string, std::pair<LaunchFn, AttrFn>> m;
  return m;
}
void vg4_register(const char* key, LaunchFn f, AttrFn a) { reg()[key] = {f, a}; }
}  // namespace vg4

template <class T>
static T* opt(const torch::Tensor& x) {
  return x.numel() ? reinterpret_cast<T*>(x.data_ptr()) : nullptr;
}

// fs: [SDK, MUK, SDV, MUV] fp32 (empty = unused) [+ CBS fp32 [Hkv][2], the CB8 table scales], mb: [MBK, MBV] fp16 (empty = unused); out / cnt for the fused combine
static void run(const std::string& key, torch::Tensor qkv, torch::Tensor kp, torch::Tensor vp, torch::Tensor kt,
                torch::Tensor vt, torch::Tensor invf, torch::Tensor OP, torch::Tensor MP, torch::Tensor LP,
                std::vector<torch::Tensor> fs, std::vector<torch::Tensor> mb, torch::Tensor out, torch::Tensor cnt,
                int64_t ctx, int64_t chunk, double qk_scale, int64_t splits, int64_t T, int64_t HKV, int64_t BH) {
  auto it = vg4::reg().find(key);
  TORCH_CHECK(it != vg4::reg().end(), "vqgen_l4: unknown config ", key);
  TORCH_CHECK((fs.size() == 4 || fs.size() == 5) && mb.size() == 2, "vqgen_l4: fs / mb sizes");
  vg4::Args a;
  a.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  a.kp = kp.data_ptr<uint8_t>();
  a.vp = vp.data_ptr<uint8_t>();
  a.kt = kt.data_ptr<uint8_t>();
  a.vt = vt.data_ptr<uint8_t>();
  a.invf = invf.data_ptr<float>();
  a.OP = OP.data_ptr<float>();
  a.MP = MP.data_ptr<float>();
  a.LP = LP.data_ptr<float>();
  a.SDK = opt<const float>(fs[0]);
  a.MUK = opt<const float>(fs[1]);
  a.SDV = opt<const float>(fs[2]);
  a.MUV = opt<const float>(fs[3]);
  a.CBS = fs.size() > 4 ? opt<const float>(fs[4]) : nullptr;
  a.MBK = opt<const __half>(mb[0]);
  a.MBV = opt<const __half>(mb[1]);
  a.out = out.numel() ? out.data_ptr() : nullptr;
  a.cnt = opt<int>(cnt);
  a.out_f32 = out.numel() && out.scalar_type() == torch::kFloat32;
  a.ctx = (int)ctx;
  a.chunk = (int)chunk;
  a.sq_r = (int)qkv.stride(0);
  a.splits = (int)splits;
  a.T = (int)T;
  a.HKV = (int)HKV;
  a.BH = (int)BH;
  a.qk_scale = (float)qk_scale;
  a.QPOS = a.LO = a.HI = nullptr;
  a.SPT = a.OFF = 0;
  it->second.first(a, c10::cuda::getCurrentCUDAStream());
}
// RG configs (e2e, experiments/26_magicvq/e2e_vqb.py): q of sequence b at qpos[b] (int32 [B]), VQ tokens [lo[b], hi[b]),
// partial of split sp into workspace slot bh spt + off + sp (OP / MP / LP with 16 rows per slot); no fused combine.
static void run_rg(const std::string& key, torch::Tensor qkv, torch::Tensor kp, torch::Tensor vp, torch::Tensor kt,
                   torch::Tensor vt, torch::Tensor invf, torch::Tensor OP, torch::Tensor MP, torch::Tensor LP,
                   std::vector<torch::Tensor> fs, std::vector<torch::Tensor> mb, torch::Tensor qpos, torch::Tensor lo,
                   torch::Tensor hi, int64_t chunk, double qk_scale, int64_t splits, int64_t spt, int64_t off, int64_t T,
                   int64_t HKV, int64_t BH) {
  auto it = vg4::reg().find(key);
  TORCH_CHECK(it != vg4::reg().end(), "vqgen_l4: unknown config ", key);
  TORCH_CHECK((fs.size() == 4 || fs.size() == 5) && mb.size() == 2, "vqgen_l4: fs / mb sizes");
  TORCH_CHECK(qpos.scalar_type() == torch::kInt32 && lo.scalar_type() == torch::kInt32 &&
                  hi.scalar_type() == torch::kInt32, "vqgen_l4 run_rg: int32 qpos / lo / hi");
  TORCH_CHECK(T % 128 == 0 && off + splits <= spt, "vqgen_l4 run_rg: T % 128, slots");
  vg4::Args a;
  a.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  a.kp = kp.data_ptr<uint8_t>();
  a.vp = vp.data_ptr<uint8_t>();
  a.kt = kt.data_ptr<uint8_t>();
  a.vt = vt.data_ptr<uint8_t>();
  a.invf = invf.data_ptr<float>();
  a.OP = OP.data_ptr<float>();
  a.MP = MP.data_ptr<float>();
  a.LP = LP.data_ptr<float>();
  a.SDK = opt<const float>(fs[0]);
  a.MUK = opt<const float>(fs[1]);
  a.SDV = opt<const float>(fs[2]);
  a.MUV = opt<const float>(fs[3]);
  a.CBS = fs.size() > 4 ? opt<const float>(fs[4]) : nullptr;
  a.MBK = opt<const __half>(mb[0]);
  a.MBV = opt<const __half>(mb[1]);
  a.out = nullptr;
  a.cnt = nullptr;
  a.out_f32 = 0;
  a.ctx = 0;
  a.chunk = (int)chunk;
  a.sq_r = (int)qkv.stride(0);
  a.splits = (int)splits;
  a.T = (int)T;
  a.HKV = (int)HKV;
  a.BH = (int)BH;
  a.qk_scale = (float)qk_scale;
  a.QPOS = qpos.data_ptr<int>();
  a.LO = lo.data_ptr<int>();
  a.HI = hi.data_ptr<int>();
  a.SPT = (int)spt;
  a.OFF = (int)off;
  it->second.first(a, c10::cuda::getCurrentCUDAStream());
}
static std::vector<int64_t> attr(const std::string& key) {
  auto it = vg4::reg().find(key);
  TORCH_CHECK(it != vg4::reg().end(), "vqgen_l4: unknown config ", key);
  int r = 0, s = 0, l = 0;
  int e = it->second.second(&r, &s, &l);
  return {r, s, e, l};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &run);
  m.def("run_rg", &run_rg);
  m.def("attr", &attr);
}
