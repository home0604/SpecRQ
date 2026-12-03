// vqb draft encoder, generic template (2026-12-03): fused 128-token block mean + greedy residual argmin encode of
// d in {4, 8}, K1 <= 256 (stage 1) and optionally K2 <= 256 (stage 2, residual), all layers / sides / heads / blocks in
// one launch. Same definition as csrc/vqb_enc.cu (d4 K256, 1 stage), which it reproduces for that template:
//   mean   per channel over the block's rows >= SK, fixed order (thread (c, half) sums its 64 rows sequentially, then
//          half 0 + half 1), stored fp16 (mean / sd); x standardised with the STORED value: xs = (x - m16 * sd) / sd
//   code   stage s: argmin_c |c|^2 - 2 (((r0 c0 + r1 c1) + r2 c2) + ...) in fp32 (fma chain over the d channels of the
//          sub-vector), codewords in ascending order, strict '<' (lowest index on exact ties = torch argmin);
//          |c|^2 = CN (computed by torch as (cb * cb).sum(-1), as specrq.vq.codec.encode_stages); stage 1 reads r = xs,
//          stage 2 reads r = xs - cb1[code1] (fp32 subtraction per channel, as encode_stages).
// Deterministic: no atomics; every value has one fixed reduction order.
// Layout: kv [L*2 (lkv), B*Hkv (bh), T, 128] bf16 with strides s_lkv / s_bh (elements); codes: stage plane s at
// codes + s p_st, each [lkv, bh, Tc, 128 / d] uint8 with strides p_lkv / p_bh; mb [lkv, bh, nblkc, 128] fp16
// contiguous; cb1 [lkv, Hkv, K1, d] fp32, cn1 [lkv, Hkv, K1]; cb2 / cn2 the same with K2 (S 2); sd [lkv, Hkv, 128];
// blo / bhi int32 [B] (block range per sequence); grid (nj, B*Hkv, L*2), 256 threads.
// Template: DS (d) and S (stages); K1 / K2 are run-time loop bounds (<= 256).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int NB = 128, DH = 128, NTH = 256, KMAX = 256;

template <int DS, int N>
__device__ __forceinline__ void argmin_cb(const float (&r)[N][DS], const float* __restrict__ scb,
                                          const float* __restrict__ scn, int K, float (&best)[N], int (&idx)[N]) {
  // best / idx [N]; r [N][DS]; codewords scb [K][DS] (smem)
#pragma unroll
  for (int k = 0; k < N; ++k) {
    best[k] = __int_as_float(0x7f800000);
    idx[k] = 0;
  }
#pragma unroll 2
  for (int cw = 0; cw < K; ++cw) {
    float w[DS];
#pragma unroll
    for (int q = 0; q < DS; q += 4) {
      const float4 v = *reinterpret_cast<const float4*>(scb + cw * DS + q);
      w[q] = v.x;
      w[q + 1] = v.y;
      w[q + 2] = v.z;
      w[q + 3] = v.w;
    }
    const float nn = scn[cw];
#pragma unroll
    for (int k = 0; k < N; ++k) {
      float dot = __fmul_rn(r[k][0], w[0]);
#pragma unroll
      for (int q = 1; q < DS; ++q) dot = __fmaf_rn(r[k][q], w[q], dot);
      const float d = __fmaf_rn(-2.f, dot, nn);
      const bool lt = d < best[k];
      best[k] = lt ? d : best[k];
      idx[k] = lt ? cw : idx[k];
    }
  }
}

template <int DS, int S>
__global__ void __launch_bounds__(NTH, 2)
vqb_encg_kernel(const __nv_bfloat16* __restrict__ kv, uint8_t* __restrict__ codes, __half* __restrict__ mb,
                const float* __restrict__ cb1, const float* __restrict__ cn1, const float* __restrict__ cb2,
                const float* __restrict__ cn2, const float* __restrict__ sd, const int* __restrict__ blo,
                const int* __restrict__ bhi, int64_t s_lkv, int64_t s_bh, int64_t p_lkv, int64_t p_bh, int64_t p_st,
                int nblkc, int BH, int hkv, int sk, int K1, int K2) {
  constexpr int NSV = DH / DS, SPT = NB * NSV / NTH;  // sub-vectors per thread: 16 (d4), 8 (d8)
  static_assert(NTH % NSV == 0, "sub-vector index fixed per thread");
  const int j = blockIdx.x, bh = blockIdx.y, lkv = blockIdx.z;
  const int b = bh / hkv, h = bh % hkv;
  const int blk = blo[b] + j;
  if (blk >= bhi[b]) return;
  __shared__ __align__(16) float s_cb1[KMAX * DS];
  __shared__ float s_cn1[KMAX];
  __shared__ __align__(16) float s_cb2[S == 2 ? KMAX * DS : 4];
  __shared__ float s_cn2[S == 2 ? KMAX : 1];
  __shared__ float s_part[DH];
  __shared__ float s_m[DH], s_sd[DH];
  const int tid = threadIdx.x;
  const int64_t hb = (int64_t)lkv * hkv + h;
  for (int i = tid; i < K1 * DS; i += NTH) s_cb1[i] = cb1[hb * K1 * DS + i];
  for (int i = tid; i < K1; i += NTH) s_cn1[i] = cn1[hb * K1 + i];
  if constexpr (S == 2) {
    for (int i = tid; i < K2 * DS; i += NTH) s_cb2[i] = cb2[hb * K2 * DS + i];
    for (int i = tid; i < K2; i += NTH) s_cn2[i] = cn2[hb * K2 + i];
  }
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
  // ---- encode: sub-vector s = tid + 256 k (token s / NSV, sub-vector v = s % NSV = tid % NSV: fixed per thread)
  const int v = tid % NSV;
  float m[DS], sv[DS];
#pragma unroll
  for (int q = 0; q < DS; ++q) {
    m[q] = s_m[DS * v + q];
    sv[q] = s_sd[DS * v + q];
  }
  float r[SPT][DS], best[SPT];
  int idx[SPT];
#pragma unroll
  for (int k = 0; k < SPT; ++k) {
    const int tok = (tid + NTH * k) / NSV;
    const __nv_bfloat16* p = x + tok * DH + DS * v;
#pragma unroll
    for (int q = 0; q < DS; q += 4) {
      const uint2 raw = *reinterpret_cast<const uint2*>(p + q);
      const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 bb = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      r[k][q] = __fdiv_rn(__fsub_rn(__low2float(a), m[q]), sv[q]);
      r[k][q + 1] = __fdiv_rn(__fsub_rn(__high2float(a), m[q + 1]), sv[q + 1]);
      r[k][q + 2] = __fdiv_rn(__fsub_rn(__low2float(bb), m[q + 2]), sv[q + 2]);
      r[k][q + 3] = __fdiv_rn(__fsub_rn(__high2float(bb), m[q + 3]), sv[q + 3]);
    }
  }
  argmin_cb<DS, SPT>(r, s_cb1, s_cn1, K1, best, idx);
  uint8_t* dst = codes + (int64_t)lkv * p_lkv + (int64_t)bh * p_bh + (int64_t)blk * NB * NSV;
#pragma unroll
  for (int k = 0; k < SPT; ++k) dst[tid + NTH * k] = (uint8_t)idx[k];
  if constexpr (S == 2) {
#pragma unroll
    for (int k = 0; k < SPT; ++k) {
#pragma unroll
      for (int q = 0; q < DS; ++q) r[k][q] = __fsub_rn(r[k][q], s_cb1[idx[k] * DS + q]);
    }
    argmin_cb<DS, SPT>(r, s_cb2, s_cn2, K2, best, idx);
#pragma unroll
    for (int k = 0; k < SPT; ++k) dst[p_st + tid + NTH * k] = (uint8_t)idx[k];
  }
}
}  // namespace

// kv: [L*2, B*Hkv, T, 128] view (any outer strides; the last two dims contiguous); codes: [S, L*2, B*Hkv, Tc, 128 / d]
// view (stage stride p_st = codes.stride(0); the last two dims contiguous); mb [L*2, B*Hkv, nblkc, 128] contiguous;
// cb1 [L*2, Hkv, K1, d], cn1 [L*2, Hkv, K1]; cb2 / cn2 (S 2; else empty); sd [L*2, Hkv, 128] (all fp32, contiguous)
void encode(torch::Tensor kv, torch::Tensor codes, torch::Tensor mb, torch::Tensor cb1, torch::Tensor cn1,
            torch::Tensor cb2, torch::Tensor cn2, torch::Tensor sd, torch::Tensor blo, torch::Tensor bhi, int64_t nj,
            int64_t hkv, int64_t sk) {
  TORCH_CHECK(kv.dim() == 4 && kv.size(3) == DH && kv.stride(3) == 1 && kv.stride(2) == DH);
  TORCH_CHECK(kv.scalar_type() == at::kBFloat16 && codes.scalar_type() == at::kByte && mb.scalar_type() == at::kHalf);
  TORCH_CHECK(codes.dim() == 5 && cb1.dim() == 4);
  const int S = codes.size(0), DS = cb1.size(3), K1 = cb1.size(2), NSV = DH / DS;
  TORCH_CHECK((DS == 4 || DS == 8) && (S == 1 || S == 2) && K1 >= 1 && K1 <= KMAX, "vqb_encg: d 4 / 8, S 1 / 2, K <= 256");
  TORCH_CHECK(codes.size(4) == NSV && codes.stride(4) == 1 && codes.stride(3) == NSV && mb.is_contiguous() &&
              cb1.is_contiguous() && cn1.is_contiguous() && sd.is_contiguous());
  TORCH_CHECK(cb1.scalar_type() == at::kFloat && cn1.scalar_type() == at::kFloat && sd.scalar_type() == at::kFloat);
  int K2 = 0;
  if (S == 2) {
    TORCH_CHECK(cb2.dim() == 4 && cb2.size(3) == DS && cb2.is_contiguous() && cn2.is_contiguous() &&
                cb2.scalar_type() == at::kFloat && cn2.scalar_type() == at::kFloat);
    K2 = cb2.size(2);
    TORCH_CHECK(K2 >= 1 && K2 <= KMAX);
  }
  const int LKV = kv.size(0), BH = kv.size(1);
  if (nj <= 0) return;
  dim3 grid(nj, BH, LKV);
  auto st = at::cuda::getCurrentCUDAStream();
  const float* c2 = S == 2 ? cb2.data_ptr<float>() : nullptr;
  const float* n2 = S == 2 ? cn2.data_ptr<float>() : nullptr;
#define VQB_ENCG_LAUNCH(D_, S_)                                                                                       \
  vqb_encg_kernel<D_, S_><<<grid, NTH, 0, st>>>(                                                                     \
      reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()), codes.data_ptr<uint8_t>(),                              \
      reinterpret_cast<__half*>(mb.data_ptr()), cb1.data_ptr<float>(), cn1.data_ptr<float>(), c2, n2,               \
      sd.data_ptr<float>(), blo.data_ptr<int>(), bhi.data_ptr<int>(), kv.stride(0), kv.stride(1), codes.stride(1),  \
      codes.stride(2), codes.stride(0), (int)mb.size(2), BH, (int)hkv, (int)sk, K1, K2)
  if (DS == 4 && S == 1) VQB_ENCG_LAUNCH(4, 1);
  else if (DS == 4) VQB_ENCG_LAUNCH(4, 2);
  else if (S == 1) VQB_ENCG_LAUNCH(8, 1);
  else VQB_ENCG_LAUNCH(8, 2);
#undef VQB_ENCG_LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode", &encode, "vqb fused block mean + generic (d 4 / 8, K <= 256, 1 / 2 stage) residual encode");
}
