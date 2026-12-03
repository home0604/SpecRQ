// E11 vqb draft encoder (CUDA): fused 128-token block mean + d4 K256 argmin encode, all layers / sides / heads / blocks
// in one launch. Same definition as e2e_vqb._vqb_enc2 (Triton), see there:
//   mean   per channel over the block's rows >= SK, fixed order (thread (c, half) sums its 64 rows sequentially, then
//          half 0 + half 1), stored fp16 (mean / sd); x standardised with the STORED value: xs = (x - m16 * sd) / sd
//   code   argmin_c |c|^2 - 2 (((x0 c0 + x1 c1) + x2 c2) + x3 c3) in fp32, codewords in ascending order, strict '<'
//          (lowest index on exact ties = torch argmin). |c|^2 = CN (computed by torch as (cb * cb).sum(-1)).
// Deterministic: no atomics; every value has one fixed reduction order.
// Layout: kv [L*2 (lkv), B*Hkv (bh), T, 128] bf16 with strides s_lkv / s_bh (elements); codes [lkv, bh, Tc, 32] uint8
// with strides p_lkv / p_bh; mb [lkv, bh, nblkc, 128] fp16 contiguous; cb [lkv, Hkv, 256, 4] fp32; cn [lkv, Hkv, 256];
// sd [lkv, Hkv, 128]; blo / bhi int32 [B] (block range per sequence); grid (nj, B*Hkv, L*2), 256 threads.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int NB = 128, DH = 128, NSV = 32, C = 256, NTH = 256, SPT = NB * NSV / NTH;  // 16 sub-vectors / thread

__global__ void __launch_bounds__(NTH, 2)
vqb_enc_kernel(const __nv_bfloat16* __restrict__ kv, uint8_t* __restrict__ codes, __half* __restrict__ mb,
               const float4* __restrict__ cb, const float* __restrict__ cn, const float* __restrict__ sd,
               const int* __restrict__ blo, const int* __restrict__ bhi, int64_t s_lkv, int64_t s_bh, int64_t p_lkv,
               int64_t p_bh, int nblkc, int BH, int hkv, int sk) {
  const int j = blockIdx.x, bh = blockIdx.y, lkv = blockIdx.z;
  const int b = bh / hkv, h = bh % hkv;
  const int blk = blo[b] + j;
  if (blk >= bhi[b]) return;
  __shared__ float4 s_cb[C];
  __shared__ float s_cn[C];
  __shared__ float s_part[DH];
  __shared__ float s_m[DH], s_sd[DH];
  const int tid = threadIdx.x;
  const int64_t hb = (int64_t)lkv * hkv + h;
  s_cb[tid] = cb[hb * C + tid];
  s_cn[tid] = cn[hb * C + tid];
  const __nv_bfloat16* x = kv + (int64_t)lkv * s_lkv + (int64_t)bh * s_bh + (int64_t)blk * NB * DH;
  // ---- block mean: thread (c = tid % 128, half = tid / 128) sums rows [64 half, 64 half + 64) >= sk in order
  const int c = tid & (DH - 1), half = tid >> 7;
  float acc = 0.f;
  const int t0 = blk * NB + half * (NB / 2);
#pragma unroll 8
  for (int i = 0; i < NB / 2; ++i) {
    const float v = __bfloat162float(x[(half * (NB / 2) + i) * DH + c]);
    acc += (t0 + i >= sk) ? v : 0.f;
  }
  if (half == 1) s_part[c] = acc;
  __syncthreads();
  if (half == 0) {
    const int cnt = NB - min(max(sk - blk * NB, 0), NB);
    const float sdc = sd[hb * DH + c];
    const float tot = acc + s_part[c];
    const __half m16 = __float2half_rn(tot / (float)cnt / sdc);
    mb[(((int64_t)lkv * BH + bh) * nblkc + blk) * DH + c] = m16;
    s_m[c] = __half2float(m16) * sdc;
    s_sd[c] = sdc;
  }
  __syncthreads();
  // ---- encode: sub-vector s = tid + 256 k (token s / 32, sub-vector v = s % 32 = tid % 32: fixed per thread)
  const int v = tid & (NSV - 1);
  float m[4], sv[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    m[q] = s_m[4 * v + q];
    sv[q] = s_sd[4 * v + q];
  }
  float x0[SPT], x1[SPT], x2[SPT], x3[SPT], best[SPT];
  int idx[SPT];
#pragma unroll
  for (int k = 0; k < SPT; ++k) {
    const int tok = (tid + NTH * k) / NSV;
    const uint2 raw = *reinterpret_cast<const uint2*>(x + tok * DH + 4 * v);
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 bb = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    x0[k] = __fdiv_rn(__fsub_rn(__low2float(a), m[0]), sv[0]);
    x1[k] = __fdiv_rn(__fsub_rn(__high2float(a), m[1]), sv[1]);
    x2[k] = __fdiv_rn(__fsub_rn(__low2float(bb), m[2]), sv[2]);
    x3[k] = __fdiv_rn(__fsub_rn(__high2float(bb), m[3]), sv[3]);
    best[k] = __int_as_float(0x7f800000);
    idx[k] = 0;
  }
#pragma unroll 2
  for (int cw = 0; cw < C; ++cw) {
    const float4 w = s_cb[cw];
    const float nn = s_cn[cw];
#pragma unroll
    for (int k = 0; k < SPT; ++k) {
      float dot = __fmul_rn(x0[k], w.x);
      dot = __fmaf_rn(x1[k], w.y, dot);
      dot = __fmaf_rn(x2[k], w.z, dot);
      dot = __fmaf_rn(x3[k], w.w, dot);
      const float d = __fmaf_rn(-2.f, dot, nn);
      const bool lt = d < best[k];
      best[k] = lt ? d : best[k];
      idx[k] = lt ? cw : idx[k];
    }
  }
  uint8_t* dst = codes + (int64_t)lkv * p_lkv + (int64_t)bh * p_bh + (int64_t)blk * NB * NSV;
#pragma unroll
  for (int k = 0; k < SPT; ++k) dst[tid + NTH * k] = (uint8_t)idx[k];
}
}  // namespace

// kv: [L*2, B*Hkv, T, 128] view (any outer strides; the last two dims contiguous), codes [L*2, B*Hkv, Tc, 32] (last
// two contiguous), mb [L*2, B*Hkv, nblkc, 128] contiguous, cb [L*2, Hkv, 256, 4], cn [L*2, Hkv, 256], sd [L*2, Hkv, 128]
void encode(torch::Tensor kv, torch::Tensor codes, torch::Tensor mb, torch::Tensor cb, torch::Tensor cn,
            torch::Tensor sd, torch::Tensor blo, torch::Tensor bhi, int64_t nj, int64_t hkv, int64_t sk) {
  TORCH_CHECK(kv.dim() == 4 && kv.size(3) == DH && kv.stride(3) == 1 && kv.stride(2) == DH);
  TORCH_CHECK(kv.scalar_type() == at::kBFloat16 && codes.scalar_type() == at::kByte && mb.scalar_type() == at::kHalf);
  TORCH_CHECK(codes.stride(3) == 1 && codes.stride(2) == NSV && mb.is_contiguous() && cb.is_contiguous() &&
              cn.is_contiguous() && sd.is_contiguous());
  TORCH_CHECK(cb.scalar_type() == at::kFloat && cn.scalar_type() == at::kFloat && sd.scalar_type() == at::kFloat);
  const int LKV = kv.size(0), BH = kv.size(1);
  if (nj <= 0) return;
  dim3 grid(nj, BH, LKV);
  vqb_enc_kernel<<<grid, NTH, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()), codes.data_ptr<uint8_t>(),
      reinterpret_cast<__half*>(mb.data_ptr()), reinterpret_cast<const float4*>(cb.data_ptr<float>()),
      cn.data_ptr<float>(), sd.data_ptr<float>(), blo.data_ptr<int>(), bhi.data_ptr<int>(), kv.stride(0),
      kv.stride(1), codes.stride(0), codes.stride(1), (int)mb.size(2), BH, (int)hkv, (int)sk);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("encode", &encode, "vqb fused block mean + d4 K256 encode"); }
