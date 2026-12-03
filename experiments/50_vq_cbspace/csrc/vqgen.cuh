// E10 C1 Level 2: VQ draft attention generalised over codebook configs (d, K, S, f, p), dummy codebooks. Built on the K1
// generic kernel skeleton (experiments/49_kivi_hopper/csrc/kivi_gen.cuh, its best structure A4 b / A5 a / A6 b):
// K and V^T are the mma A operands (vqmma layout of experiments/36_vqattn_struct), tokens split across warps, each warp
// with its own cp.async ring of code planes, warp partials merged in smem, split combine separate.
// Storage (dummy, per layer): codes uint8 planes [S][B*Hkv][T][NSV * CB] (NSV = 128 / d sub-vectors per token, CB = 1 byte
// for K <= 256 else 2, little endian), K and V separately; codebook tables [Hkv][S][K][d] in fp16 / fp8 e4m3 / int8
// (per-codebook int8 scale and the per-channel K / V scale + mean of the block-normalised formats fold into q and the
// output: not applied to dummy data). The last stage with F > 0 exists only on 16-token tiles with (t / 16) % 4 < F
// ("1 + f", f = F / 4); its plane is read only for those tiles. Tables are copied into smem once per block (RK / RV
// replicas: entry e, replica r at (e R + r) EB, lane uses r = lane % R).
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace vg {

struct Args {
  const __nv_bfloat16* qkv;
  const uint8_t *kp, *vp;    // code planes
  const uint8_t *kt, *vt;    // tables [Hkv][S][K][EB]
  const float* invf;
  float *OP, *MP, *LP;
  int ctx, chunk, sq_r, splits, T, HKV, BH;
  float qk_scale;
};
typedef void (*LaunchFn)(const Args&, cudaStream_t);
typedef int (*AttrFn)(int*, int*, int*);
void vg_register(const char* key, LaunchFn f, AttrFn a);
struct Reg {
  Reg(const char* k, LaunchFn f, AttrFn a) { vg_register(k, f, a); }
};

__device__ __forceinline__ uint32_t s2u(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t hadd2u(uint32_t a, uint32_t b) {
  __half2 r = __hadd2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ float fast_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s2u(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }
__device__ __forceinline__ void fp8x4(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{.reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b;}"
      : "=r"(lo), "=r"(hi)
      : "r"(x));
}
__device__ __forceinline__ void int8x4(uint32_t x, uint32_t& lo, uint32_t& hi) {
  const uint32_t y = x ^ 0x80808080u;
  uint32_t a, b;
  asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(a) : "r"(y), "r"(0x64646464u));
  asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(b) : "r"(y), "r"(0x64646464u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(lo) : "r"(a), "r"(0x64806480u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(hi) : "r"(b), "r"(0x64806480u));
}

template <class C>
struct VL {
  static constexpr int K = 1 << C::LK, PB = C::P == 0 ? 2 : 1, EB = C::D * PB, NH = C::D / 2, NSV = 128 / C::D;
  // stages >= 1 may use another K (LK2; 0 = same as stage 0). Code bits per stage: 4 (K <= 16, two codes per byte),
  // 8 (K <= 256) or 16; plane bytes per token CBT_s = NSV x bits / 8
  static constexpr int LK1 = C::LK2 ? C::LK2 : C::LK, K1 = 1 << LK1;
  static constexpr int BITS0 = C::LK <= 4 ? 4 : (C::LK <= 8 ? 8 : 16), BITS1 = LK1 <= 4 ? 4 : (LK1 <= 8 ? 8 : 16);
  static constexpr int CB = BITS0 / 8 > 0 ? BITS0 / 8 : 1, CBT = NSV * BITS0 / 8, CBT1 = NSV * BITS1 / 8;
  static constexpr int ST = 16 * C::SUB;
  static constexpr int TENT = K + (C::S - 1) * K1;                        // table entries (all stages)
  static constexpr int NT = C::SH ? 1 : C::HB;                            // tables per side (S2b)
  static constexpr int TK1 = TENT * EB * C::RK, TV1 = TENT * EB * C::RV;
  static constexpr int TK = NT * TK1, TV = NT * TV1;
  static constexpr int PER = 128 / EB;                                     // entries per 128-byte row (S1c swizzle)
  static constexpr int RING_OFF = (TK + TV + 15) / 16 * 16;
  static constexpr int PL = ST * CBT, PL1 = ST * CBT1;          // bytes of a stage-0 / later plane per pipeline slot
  static constexpr int SIDEB = PL + (C::S - 1) * PL1;           // one side (K or V) of one slot
  static constexpr int UNIT = C::STG * 2 * SIDEB;               // per warp ring
  __host__ __device__ static constexpr int toff(int s) { return s == 0 ? 0 : K + (s - 1) * K1; }  // table entry offset
  __host__ __device__ static constexpr int poff(int s) { return s == 0 ? 0 : PL + (s - 1) * PL1; }  // slot plane offset
  __host__ __device__ static constexpr int cbt(int s) { return s == 0 ? CBT : CBT1; }
  static constexpr int TOTAL = RING_OFF + C::NW * UNIT;
  static constexpr int MERGE = RING_OFF + C::NW * (4 * 128 + 8) * 4;
  static constexpr int BYTES = TOTAL > MERGE ? TOTAL : MERGE;
};

// codeword (stage s, code e) from a replicated smem table -> NH half2
template <class C>
__device__ __forceinline__ void cw(const uint8_t* tab, int s, uint32_t e, int R, int r, uint32_t* h) {
  using L = VL<C>;
  if constexpr (C::SW) e = (e & ~(uint32_t)(L::PER - 1)) | ((e ^ (e / L::PER)) & (L::PER - 1));  // R = 1
  const uint8_t* p = tab + ((size_t)(L::toff(s) + e) * R + r) * L::EB;
  uint32_t raw[L::EB / 4];
  if constexpr (L::EB == 4) {
    raw[0] = *reinterpret_cast<const uint32_t*>(p);
  } else if constexpr (L::EB == 8) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    raw[0] = v.x; raw[1] = v.y;
  } else {
#pragma unroll
    for (int i = 0; i < L::EB / 16; i++) {
      const uint4 v = *reinterpret_cast<const uint4*>(p + 16 * i);
      raw[4 * i] = v.x; raw[4 * i + 1] = v.y; raw[4 * i + 2] = v.z; raw[4 * i + 3] = v.w;
    }
  }
  if constexpr (C::P == 0) {
#pragma unroll
    for (int i = 0; i < L::NH; i++) h[i] = raw[i];
  } else {
#pragma unroll
    for (int i = 0; i < L::EB / 4; i++) {
      if constexpr (C::P == 1) fp8x4(raw[i], h[2 * i], h[2 * i + 1]);
      else int8x4(raw[i], h[2 * i], h[2 * i + 1]);
    }
  }
}

// NB bytes of codes (NB in 1, 2, 4, 8, 16) as words
template <int NB>
struct CW {
  uint32_t w[NB >= 4 ? NB / 4 : 1];
};
template <int NB>
__device__ __forceinline__ CW<NB> ldc(const uint8_t* p) {
  CW<NB> r;
  if constexpr (NB == 1) r.w[0] = *p;
  else if constexpr (NB == 2) r.w[0] = *reinterpret_cast<const uint16_t*>(p);
  else if constexpr (NB == 4) r.w[0] = *reinterpret_cast<const uint32_t*>(p);
  else if constexpr (NB == 8) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    r.w[0] = v.x; r.w[1] = v.y;
  } else {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    r.w[0] = v.x; r.w[1] = v.y; r.w[2] = v.z; r.w[3] = v.w;
  }
  return r;
}
template <int NB, int BITS, int KK>
__device__ __forceinline__ uint32_t cext(const CW<NB>& c, int i) {  // code i (BITS wide) of a word-loaded run
  const int b = i * BITS;
  return (c.w[b >> 5] >> (b & 31)) & (KK - 1);
}
template <class C>
__device__ __forceinline__ uint32_t code_at(const uint8_t* plane, int tok, int sv) {
  using L = VL<C>;
  if constexpr (L::CB == 1) return plane[tok * L::CBT + sv] & (L::K - 1);
  else return *reinterpret_cast<const uint16_t*>(plane + tok * L::CBT + 2 * sv) & (L::K - 1);
}

// nvcc 12.4-12.8 (E11 xhw, A100 octopus) reject __launch_bounds__ together with __maxnreg__; there the kernel keeps only
// __maxnreg__ (with NW * 32 <= 256 threads the bound allows 255 registers, so MB is the binding cap either way).
// nvcc >= 12.9 (H200 path) compiles the original declaration unchanged.
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ < 9)
#define VG_BOUNDS(C) __maxnreg__(C::MB)
#else
#define VG_BOUNDS(C) __launch_bounds__(C::NW * 32) __maxnreg__(C::MB)
#endif
template <class C>
__global__ void VG_BOUNDS(C) vq_gen(Args a) {
  using L = VL<C>;
  constexpr int D = 128, G = 4, BM = 16, NW = C::NW, S = C::S, STG = C::STG, SUB = C::SUB, ST = L::ST;
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  // S2a: HB KV heads per block; warp w serves head hl = w % HB, sub-chunk wi = w / HB of that head's chunk
  constexpr int HB = C::HB, WPG = NW / HB;
  const int hl = warp % HB, wi = warp / HB;
  const int bh0 = blockIdx.x * HB, bh = bh0 + hl, b = bh / a.HKV, h = bh % a.HKV;
  const int n = a.ctx + 1;
  const int wchunk = a.chunk / WPG;
  const int ustart = blockIdx.y * a.chunk + wi * wchunk, uend = min(ustart + wchunk, n);
  // ---- tables -> smem with replicas (4-byte granularity)
  // S2b: one table per head of the block (SH 0) or one shared by its HB heads (SH 1, the first head's codebook)
  static_assert(!(C::SW && C::LK2), "swizzle with a different later-stage K not supported");
  auto pos = [&](int se) {  // S1c: XOR-swizzled entry position inside its 128-byte row
    if constexpr (C::SW) {
      const int s_ = se / L::K, e = se % L::K;
      return s_ * L::K + ((e & ~(L::PER - 1)) | ((e ^ (e / L::PER)) & (L::PER - 1)));
    } else {
      return se;
    }
  };
#pragma unroll 1
  for (int th = 0; th < L::NT; th++) {
    const int hs = (bh0 % a.HKV) + th;
    const uint32_t* gk = reinterpret_cast<const uint32_t*>(a.kt + (size_t)hs * L::TENT * L::EB);
    const uint32_t* gv = reinterpret_cast<const uint32_t*>(a.vt + (size_t)hs * L::TENT * L::EB);
    constexpr int W4 = L::EB / 4;
    uint32_t* dk = reinterpret_cast<uint32_t*>(smem + th * L::TK1);
    uint32_t* dv = reinterpret_cast<uint32_t*>(smem + L::TK + th * L::TV1);
    for (int i = threadIdx.x; i < L::TENT * W4 * C::RK; i += NW * 32) {
      const int w = i % W4, r = (i / W4) % C::RK, se = i / (W4 * C::RK);
      dk[(pos(se) * C::RK + r) * W4 + w] = gk[se * W4 + w];
    }
    for (int i = threadIdx.x; i < L::TENT * W4 * C::RV; i += NW * 32) {
      const int w = i % W4, r = (i / W4) % C::RV, se = i / (W4 * C::RV);
      dv[(pos(se) * C::RV + r) * W4 + w] = gv[se * W4 + w];
    }
  }
  const uint8_t* tk = smem + (C::SH ? 0 : hl) * L::TK1;
  const uint8_t* tv = smem + L::TK + (C::SH ? 0 : hl) * L::TV1;
  const int rk = lane % C::RK, rv = lane % C::RV;
  // ---- q (head g) B fragments in the K-as-A channel order: mma m = u (NH/2) + kk; slot 2t+e -> channel
  //      sv D + 4 kk + e, slot 2t+8+e -> sv D + 4 kk + 2 + e, sv = t NSV/4 + u
  uint32_t qa[8][2];
#pragma unroll
  for (int u = 0; u < L::NSV / 4; u++)
#pragma unroll
    for (int kk = 0; kk < L::NH / 2; kk++) {
      float v[4];
#pragma unroll
      for (int e4 = 0; e4 < 4; e4++) {
        const int c = (t * (L::NSV / 4) + u) * C::D + 4 * kk + (e4 >> 1) * 2 + (e4 & 1);
        float x = 0.f;
        if (g < G) {
          const __nv_bfloat16* qr = a.qkv + (size_t)b * a.sq_r + (size_t)(h * G + g) * D;
          const float q0 = __bfloat162float(qr[c]), qp = __bfloat162float(qr[(c + D / 2) % D]);
          const double ang = (double)__fmul_rn((float)a.ctx, a.invf[c % (D / 2)]);
          const double k2 = rint(ang * 0.15915494309189535);
          const float r = (float)fma(-k2, 2.4492935982947064e-16, fma(-k2, 6.283185307179586, ang));
          float sn, cs;
          __sincosf(r, &sn, &cs);
          x = __bfloat162float(__float2bfloat16(q0 * cs + (c < D / 2 ? -1.f : 1.f) * qp * sn)) * a.qk_scale;
        }
        v[e4] = x;
      }
      qa[u * (L::NH / 2) + kk][0] = pack_h2(v[0], v[1]);
      qa[u * (L::NH / 2) + kk][1] = pack_h2(v[2], v[3]);
    }
  __syncthreads();
  uint8_t* ring = smem + L::RING_OFF + warp * L::UNIT;
  const int nst = ustart < uend ? (uend - ustart + ST - 1) / ST : 0;
  auto has_last = [&](int tok0) { return C::F == 0 || ((tok0 / 16) % 4) < C::F; };
  auto issue = [&](int i) {
    if (i < nst) {
      const int t0 = ustart + ST * i, slot = i % STG;
#pragma unroll
      for (int s = 0; s < S; s++)
#pragma unroll
        for (int sb = 0; sb < SUB; sb++) {
          const int tt0 = t0 + 16 * sb;
          if (s == S - 1 && !has_last(tt0)) continue;
          const int cb_ = L::cbt(s), NC = cb_;  // 16-byte chunks per 16-token plane piece (16 tokens x cb_ bytes)
          // global planes: stage 0 [BH][T][CBT], then each later stage [BH][T][CBT1]
          const size_t gbase = s == 0 ? 0 : (size_t)a.BH * a.T * L::CBT + (size_t)(s - 1) * a.BH * a.T * L::CBT1;
#pragma unroll
          for (int c0 = 0; c0 < (L::CBT > L::CBT1 ? L::CBT : L::CBT1); c0 += 32) {
            const int c = c0 + lane;
            if (c < NC) {
              const int tok = tt0 + (c * 16) / cb_;
              const int ok = tok < uend ? 16 : 0;
              const size_t goff = gbase + ((size_t)bh * a.T + tt0) * cb_ + c * 16;
              uint8_t* dk = ring + (slot * 2 + 0) * L::SIDEB + L::poff(s) + sb * 16 * cb_ + c * 16;
              uint8_t* dv = ring + (slot * 2 + 1) * L::SIDEB + L::poff(s) + sb * 16 * cb_ + c * 16;
              cp16(dk, a.kp + (ok ? goff : 0), ok);
              cp16(dv, a.vp + (ok ? goff : 0), ok);
            }
          }
        }
    }
    cp_commit();
  };
#pragma unroll
  for (int i = 0; i < STG - 1; i++) issue(i);
  float acc[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  float m_i[2] = {-INFINITY, -INFINITY}, l_i[2] = {0.f, 0.f};
#pragma unroll 1
  for (int i = 0; i < nst; i++) {
    __syncwarp();
    issue(i + STG - 1);
    cp_wait<STG - 1>();
    __syncwarp();
    const int slot = i % STG;
#pragma unroll
    for (int sb = 0; sb < SUB; sb++) {
      const int t0 = ustart + ST * i + 16 * sb;
      if (t0 >= uend) break;
      // the last stage only on its tiles: two compile-time specialisations of the sub-tile body (NS = S, S - 1)
      auto body = [&](auto NSc) {
      constexpr int ns = decltype(NSc)::value;
      auto kpl = [&](int s) { return ring + (slot * 2 + 0) * L::SIDEB + L::poff(s) + sb * 16 * L::cbt(s); };
      auto vpl = [&](int s) { return ring + (slot * 2 + 1) * L::SIDEB + L::poff(s) + sb * 16 * L::cbt(s); };
      // ---- scores: sT[2 r + e] = (token g + 8 r, head 2t + e)
      float s4[4] = {0.f, 0.f, 0.f, 0.f};
      // the lane's codes of one token row: stage 0 (NBK0 bytes) and the later stages (NBK1 bytes each)
      constexpr int NBK0 = (L::NSV / 4) * L::BITS0 / 8, NBK1 = (L::NSV / 4) * L::BITS1 / 8;
      CW<NBK0> k00 = ldc<NBK0>(kpl(0) + g * L::CBT + t * NBK0), k01 = ldc<NBK0>(kpl(0) + (g + 8) * L::CBT + t * NBK0);
      CW<NBK1> k10[S], k11[S];
#pragma unroll
      for (int s = 1; s < S; s++)
        if (s < ns) {
          k10[s] = ldc<NBK1>(kpl(s) + g * L::CBT1 + t * NBK1);
          k11[s] = ldc<NBK1>(kpl(s) + (g + 8) * L::CBT1 + t * NBK1);
        }
#pragma unroll
      for (int u = 0; u < L::NSV / 4; u++) {
        uint32_t h0[L::NH], h1[L::NH];
#pragma unroll
        for (int s = 0; s < S; s++) {
          if (s < ns) {  // predicated, not a runtime break (keeps the stage loop unrolled)
            uint32_t x0[L::NH], x1[L::NH];
            const uint32_t e0 = s == 0 ? cext<NBK0, L::BITS0, L::K>(k00, u) : cext<NBK1, L::BITS1, L::K1>(k10[s], u);
            const uint32_t e1 = s == 0 ? cext<NBK0, L::BITS0, L::K>(k01, u) : cext<NBK1, L::BITS1, L::K1>(k11[s], u);
            cw<C>(tk, s, e0, C::RK, rk, x0);
            cw<C>(tk, s, e1, C::RK, rk, x1);
#pragma unroll
            for (int q = 0; q < L::NH; q++) {
              h0[q] = s == 0 ? x0[q] : hadd2u(h0[q], x0[q]);
              h1[q] = s == 0 ? x1[q] : hadd2u(h1[q], x1[q]);
            }
          }
        }
#pragma unroll
        for (int kk = 0; kk < L::NH / 2; kk++)
          mma16816(s4, h0[2 * kk], h1[2 * kk], h0[2 * kk + 1], h1[2 * kk + 1], qa[u * (L::NH / 2) + kk][0],
                   qa[u * (L::NH / 2) + kk][1]);
      }
      // ---- online softmax per head 2t + e (tokens over the 8 g-lanes)
      float alpha[2], p4[4];
      const bool tail = t0 + 16 > uend;
#pragma unroll
      for (int e = 0; e < 2; e++) {
        if (tail) {
          if (t0 + g >= uend) s4[e] = -INFINITY;
          if (t0 + 8 + g >= uend) s4[2 + e] = -INFINITY;
        }
        float mx = fmaxf(s4[e], s4[2 + e]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const float mn = fmaxf(m_i[e], mx);
        alpha[e] = fast_exp2(m_i[e] - mn);
        p4[e] = fast_exp2(s4[e] - mn);
        p4[2 + e] = fast_exp2(s4[2 + e] - mn);
        l_i[e] = l_i[e] * alpha[e] + p4[e] + p4[2 + e];
        m_i[e] = mn;
      }
      if (!__all_sync(0xffffffffu, alpha[0] == 1.f && alpha[1] == 1.f)) {
#pragma unroll
        for (int m = 0; m < 8; m++) {
          acc[m][0] *= alpha[0];
          acc[m][1] *= alpha[1];
          acc[m][2] *= alpha[0];
          acc[m][3] *= alpha[1];
        }
      }
      // ---- P^T B fragment (head g; tokens 2t, 2t+1 | 2t+8, 2t+9) by 4 shuffles
      const uint32_t P0 = pack_h2(p4[0], p4[2]), P1 = pack_h2(p4[1], p4[3]);
      const int src1 = (2 * t) * 4 + (g >> 1), src2 = (2 * t + 1) * 4 + (g >> 1);
      const uint32_t y1a = __shfl_sync(0xffffffffu, P0, src1), y1b = __shfl_sync(0xffffffffu, P1, src1);
      const uint32_t y2a = __shfl_sync(0xffffffffu, P0, src2), y2b = __shfl_sync(0xffffffffu, P1, src2);
      const uint32_t y1 = (g & 1) ? y1b : y1a, y2 = (g & 1) ? y2b : y2a;
      const uint32_t pb0 = __byte_perm(y1, y2, 0x5410u), pb1 = __byte_perm(y1, y2, 0x7632u);
      // ---- V^T: tokens 2t, 2t+1, 2t+8, 2t+9, the lane's 16 channels (16 / D sub-vectors from 16 g)
      constexpr int NV = 16 / C::D > 0 ? 16 / C::D : 1;
      uint32_t X[4][NV][L::NH];
      constexpr int NBV0 = NV * L::BITS0 / 8, NBV1 = NV * L::BITS1 / 8;
      static_assert(NV * L::BITS1 >= 8 && NV * L::BITS0 >= 8, "V codes of a lane must fill a byte");
#pragma unroll
      for (int ti = 0; ti < 4; ti++) {
        const int tok = 2 * t + (ti & 1) + 8 * (ti >> 1);
        const CW<NBV0> v0 = ldc<NBV0>(vpl(0) + tok * L::CBT + g * NBV0);
        CW<NBV1> v1[S];
#pragma unroll
        for (int s = 1; s < S; s++)
          if (s < ns) v1[s] = ldc<NBV1>(vpl(s) + tok * L::CBT1 + g * NBV1);
#pragma unroll
        for (int v = 0; v < NV; v++) {
#pragma unroll
          for (int s = 0; s < S; s++) {
            if (s < ns) {
              uint32_t x[L::NH];
              cw<C>(tv, s, s == 0 ? cext<NBV0, L::BITS0, L::K>(v0, v) : cext<NBV1, L::BITS1, L::K1>(v1[s], v), C::RV,
                    rv, x);
#pragma unroll
              for (int q = 0; q < L::NH; q++) X[ti][v][q] = s == 0 ? x[q] : hadd2u(X[ti][v][q], x[q]);
            }
          }
        }
      }
#pragma unroll
      for (int m = 0; m < 8; m++) {
        const int ca = m, cb = 8 + m;  // row g: channel 16 g + m, row g + 8: 16 g + 8 + m
        const uint32_t sel = (m & 1) ? 0x7632u : 0x5410u;
        auto W = [&](int ti, int c) { return X[ti][c / C::D][(c % C::D) / 2]; };
        const uint32_t a0 = __byte_perm(W(0, ca), W(1, ca), sel), a1 = __byte_perm(W(0, cb), W(1, cb), sel);
        const uint32_t a2 = __byte_perm(W(2, ca), W(3, ca), sel), a3 = __byte_perm(W(2, cb), W(3, cb), sel);
        mma16816(acc[m], a0, a1, a2, a3, pb0, pb1);
      }
      };
      if (C::F == 0 || has_last(t0)) body(std::integral_constant<int, S>{});
      else body(std::integral_constant<int, (S > 1 ? S - 1 : 1)>{});
    }
  }
  cp_wait<0>();
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int sh = 4; sh <= 16; sh *= 2) l_i[r] += __shfl_xor_sync(0xffffffffu, l_i[r], sh);
  __syncthreads();
  float* mo = reinterpret_cast<float*>(smem + L::RING_OFF);
  float* mmx = mo + NW * 4 * 128;
  float* mls = mmx + NW * 4;
  if (t < 2) {
#pragma unroll
    for (int m = 0; m < 8; m++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        mo[(warp * 4 + 2 * t + e) * 128 + 16 * g + m] = acc[m][e];
        mo[(warp * 4 + 2 * t + e) * 128 + 16 * g + 8 + m] = acc[m][2 + e];
      }
    if (g == 0) {
#pragma unroll
      for (int e = 0; e < 2; e++) {
        mmx[warp * 4 + 2 * t + e] = m_i[e];
        mls[warp * 4 + 2 * t + e] = l_i[e];
      }
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < HB * 4 * 128; idx += NW * 32) {
    const int hl2 = idx >> 9, r = (idx >> 7) & 3, c = idx & 127;  // merge the WPG warps of head hl2
    float M = -INFINITY;
#pragma unroll
    for (int wj = 0; wj < WPG; wj++) M = fmaxf(M, mmx[(wj * HB + hl2) * 4 + r]);
    const float Ms = M == -INFINITY ? 0.f : M;
    float o = 0.f, l = 0.f;
#pragma unroll
    for (int wj = 0; wj < WPG; wj++) {
      const int w2 = wj * HB + hl2;
      const float al = fast_exp2(mmx[w2 * 4 + r] - Ms);
      o += al * mo[(w2 * 4 + r) * 128 + c];
      l += al * mls[w2 * 4 + r];
    }
    const size_t oi = ((size_t)(bh0 + hl2) * a.splits + blockIdx.y) * BM + r;
    a.OP[oi * D + c] = o;
    if (c == 0) {
      a.MP[oi] = M;
      a.LP[oi] = l;
    }
  }
}

template <class C>
void launch(const Args& a, cudaStream_t st) {
  constexpr int SB = VL<C>::BYTES;
  auto k = vq_gen<C>;
  if (SB > 48 * 1024) cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SB);
  k<<<dim3(a.BH / C::HB, a.splits), C::NW * 32, SB, st>>>(a);
}
template <class C>
int attr(int* regs, int* smem_b, int* local_b) {
  cudaFuncAttributes fa;
  cudaError_t e = cudaFuncGetAttributes(&fa, vq_gen<C>);
  *regs = fa.numRegs;
  *local_b = (int)fa.localSizeBytes;
  *smem_b = VL<C>::BYTES;
  return (int)e;
}

}  // namespace vg
