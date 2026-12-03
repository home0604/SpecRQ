// E11 C1 Level 4 (SEARCH_SPACE.md §9): the Level 2 generic VQ attention kernel (vqgen.cuh, unchanged; this is a separate
// copy in namespace vg4) with opt-in schedule / design axes. fp16 tables, 8-bit codes (K <= 256), S 1 or 2 stages of
// the same K (or a smaller stage-2 K: LK2 below), F 0, one KV head per block. Template fields (0 = the Level 2 path):
//   D LK S NW STG SUB RK RV MB   Level 2 knobs (NW 16 allowed)
//   LD   E1a codes global -> registers, prefetched one iteration ahead (no cp.async smem ring)
//   LZ   E1b lazy online max: rescale only when a score exceeds the running max by > 8 (log2 units), one warp vote
//   JS   E1c joint softmax over the SUB 16-token tiles of an iteration (scores of all, one max decision, then P.V)
//   IL   E1d warp token interleave: warps take ST-token tiles round-robin (else one contiguous sub-chunk per warp)
//   A32  E1e 32-bit shared-window addresses for the codeword gathers (ld.shared on a u32 address)
//   TF   E1f table fill with codeword-wide stores, replica-fastest (else 4-byte words)
//   QP   E1g q prologue once per block into smem (else every lane computes its fragment values)
//   RS   E1h skewed stride of the warp-partial merge rows (157 floats, + 4 per 16 dims)
//   PS   E2b persistent blocks (SMs x blocks/SM), contiguous head-major work ranges, tables rebuilt on head change
//   FC   E2c split combine fused into the last block of each (b, head) (atomic ticket, fixed split order)
//   SC   scale folding: SDK into q, MUK' = mu / sd as q . MUK' into M, SDV / MUV' into the partial (36's real format)
//   E0   E0 128-token block mean: per tile q . MBK'_b added to the scores, (sum p over the block) MBV'_b to the output
//        (MB*' = m_b / sd, fp16 [BH][T / 128][128] read from HBM); replaces the global MUK' / MUV' terms of SC.
//        E0 1 = E0a: q . MBK'_b by each warp when it enters a block (shuffle reduction); E0 2 = E0b: q . MBK'_b of all
//        blocks of the block's chunk once in the prologue (one thread per (block, q-head), smem [blocks][4]), tiles read
//        it from smem, and MBV'_b is loaded into registers when a warp enters the block (used at its flush, so the
//        load latency is hidden behind the block's tiles); with IL the interleave is by whole 128-token blocks (chunk
//        aligned to 128)
// Fields added 2026-11-30 (e11ax, NCU limiter = issue / ALU on code unpack + gather addresses; 0 = the path above, code
// unchanged):
//   AG   gather address generation. 1: per-lane base register (table + replica offset, hoisted), code byte -> PRMT
//        (zero-extend) -> one LEA (e << log2(R EB)) + base, stage offset in the LDS immediate. 2: interleaved K / V
//        rows of 256 B (entry e: K replicas at e 256, V replicas at e 256 + 128, stage s at + s 64 KB), so the smem byte
//        offset is ONE PRMT of the code word with the lane offset (byte 1 := code byte; the smem base folds into the
//        LDS address); needs R x EB = 128 per side. AG >= 1 takes code bytes as stored (no & (K - 1)); every encoder
//        here writes codes < K, and the LD path zeroes the code registers of tiles past the range (else stale or
//        uninitialised bytes could address past a K < 256 table).
//   KL   (AG >= 1) K-side codewords loaded as 32-bit words (ld.shared.u32 per half2) instead of one 64 / 128-bit load,
//        so the words land in the mma A-quad registers directly (no IMAD.MOV fragment shuffles)
//   OC   minimum resident blocks per SM in __launch_bounds__ (0 = unspecified, as before); the driver caps MB at
//        65536 / (OC NW 32) and checks smem x OC against the per-SM limit
//   AB   ablation, TIMING ONLY, outputs are wrong by design (the driver never records them as valid candidates):
//        1 constant codeword (the code byte itself as the half2 bits: no LDS, no address math; unpack kept),
//        2 = 1 + constant codes (code words loaded and kept live, not unpacked), 3 no mma (scores 0, gathers kept live),
//        4 no code loads (no cp.async / global code loads; register code words that change every iteration)
// Fields added 2026-11-30 (e11px, precision / register axes to make OC viable; 0 = the path above, code unchanged; AB 0):
//   CB8  fp8 (e4m3) codeword tables in smem (entry D bytes instead of 2 D), one scale per (KV head, side) over all stages
//        (Args CBS [Hkv][2] = K, V scale; host-quantised with a power-of-two scale 2^(ceil(log2 amax) - 4), so stored
//        values are <= 16 and the f16 values after conversion cannot overflow ACC16 sums faster than fp16 tables). The K scale is folded into the q fragments (not into
//        q . MUK' / the block-mean terms), the V scale into the merge (o *= sv before MUV' / SDV; the E0 block-mean
//        contribution is pre-divided by sv). 1: gathered fp8 words -> f16 (cvt.rn.f16x2.e4m3x2) for the existing f16 mma
//        (V side of S 1: raw fp8 words kept, converted at the mma). 2: QK^T as fp8 mma (m16n8k32 e4m3, f32 accumulate) on
//        the raw gathered words with q in e4m3 (per q-head scale = amax / 448 over its 128 channels, applied to the f32
//        scores); S 2 = one mma per stage. P . V stays f16 (V side as CB8 1). R x EB = 128 for AG2 means R = 32 at d4.
//   ACC16 P . V accumulators in f16 (mma f16 accumulate, 16 instead of 32 registers); max / sum stay fp32. With LZ the lazy
//        threshold is 0 instead of 8 (p <= 1, as without LZ), so the f16 sums cannot grow by 2^8 between rescales.
//   QS   q fragments re-read from smem (volatile ld.shared per tile) instead of held in registers; with E0 1 also the
//        fp32 q of the block-mean dot (kblock). Exact (bit-identical to QS 0).
// Field added 2026-12-02 (d4k16, per-stage K; absent from the config struct or 0 = the path above, same constants):
//   LK2  log2 K of stage 2 (S 2 only, LK2 <= LK), e.g. D 4 LK 8 S 2 LK2 4 = K256 + K16 (P16). Codes stay one byte per
//        code per stage (the code planes, bytes and gathers per code are unchanged); only the stage-2 table shrinks to
//        K2 = 2^LK2 entries: tables [Hkv][K + K2][D] (stage 2 right after stage 0's K entries, as l2.py tent / toff), smem
//        TENT = K + K2 entries per replica (AG 0 / 1: stage 2 still starts at entry K, so every address is unchanged), AG2
//        stage 2 still at + 64 KB with K2 rows of 256 B (TK1 = 64 KB + K2 256). Stage-2 code bytes must be < K2 (AG >= 1 and
//        the gathers take them as stored).
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace vg4 {

struct Args {
  const __nv_bfloat16* qkv;
  const uint8_t *kp, *vp;  // code planes: stage 0 [BH][T][CBT], then stage 1
  const uint8_t *kt, *vt;  // tables [Hkv][S][K][D] fp16
  const float* invf;
  float *OP, *MP, *LP;
  const float *SDK, *MUK, *SDV, *MUV;  // [Hkv][128] (SC; MUK / MUV pre-divided by sd)
  const __half *MBK, *MBV;             // [BH][T / 128][128] (E0; pre-divided by sd)
  void* out;                           // FC: [B][Hkv * G * 128] bf16 (out_f32 0) or fp32
  int* cnt;                            // FC: per-BH tickets (zero; reset by the last block)
  int ctx, chunk, sq_r, splits, T, HKV, BH, out_f32;
  float qk_scale;
  const float* CBS;  // CB8: [Hkv][2] fp8 table scales (K, V); appended, the fields above keep their offsets
  // RG (e2e, opt-in): per-sequence device-side query position QPOS[b] and VQ token range [LO[b], HI[b]); the partial of
  // split sp goes to workspace slot (bh SPT + OFF + sp). Appended, the fields above keep their offsets.
  const int *QPOS, *LO, *HI;
  int SPT, OFF;
};
// RG: 0 unless the config struct defines it (struct generators without the field keep compiling, default path unchanged)
template <class C, class = void>
struct rg_of {
  static constexpr int v = 0;
};
template <class C>
struct rg_of<C, std::void_t<decltype(C::RG)>> {
  static constexpr int v = C::RG;
};
// LK2: log2 K of stage 2; C::LK unless the config struct defines a non-zero LK2 (default path: same constants)
template <class C, class = void>
struct lk2_of {
  static constexpr int v = C::LK;
};
template <class C>
struct lk2_of<C, std::void_t<decltype(C::LK2)>> {
  static constexpr int v = C::LK2 ? C::LK2 : C::LK;
};
typedef void (*LaunchFn)(const Args&, cudaStream_t);
typedef int (*AttrFn)(int*, int*, int*);
void vg4_register(const char* key, LaunchFn f, AttrFn a);
struct Reg {
  Reg(const char* k, LaunchFn f, AttrFn a) { vg4_register(k, f, a); }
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

__device__ __forceinline__ void pin(uint32_t x) { asm volatile("" ::"r"(x)); }  // AB: keep a value live

// e11px helpers
__device__ __forceinline__ void mma16832e4(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                           uint32_t b1) {  // CB8 2: fp8 QK^T
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816h(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                          uint32_t b1) {  // ACC16: f16 accumulate
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
  __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ float h2f(uint32_t w, int hi) {
  const __half2 x = *reinterpret_cast<const __half2*>(&w);
  return hi ? __high2float(x) : __low2float(x);
}
__device__ __forceinline__ uint32_t e4h2(uint32_t w, int hi) {  // fp8 pair (bytes 2 hi, 2 hi + 1 of w) -> half2 bits
  const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> (16 * hi)), __NV_E4M3);
  return (uint32_t)r.x | ((uint32_t)r.y << 16);
}
__device__ __forceinline__ uint32_t pack_e4(float a, float b, float c, float d) {  // 4 floats -> e4m3 x4 (a lowest)
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}
__device__ __forceinline__ uint2 lds64v(uint32_t ad) {  // QS: volatile (never hoisted out of the token loop)
  uint2 r;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(ad));
  return r;
}
__device__ __forceinline__ float4 lds128fv(uint32_t ad) {
  float4 r;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "r"(ad));
  return r;
}

template <class C>
struct VL {
  static_assert(C::LK <= 8, "L4: 8-bit codes only");
  static_assert(C::S == 1 || C::S == 2, "L4: 1 or 2 stages");
  static constexpr int K = 1 << C::LK, EB = C::CB8 ? C::D : C::D * 2, NH = C::D / 2, NSV = 128 / C::D, CBT = NSV;
  static constexpr int NR = EB / 4;  // 32-bit words of a stored entry (= NH for fp16 tables)
  static_assert(C::AB == 0 || !(C::CB8 || C::ACC16 || C::QS), "e11px axes: no AB ablation");
  static_assert(C::CB8 >= 0 && C::CB8 <= 2, "CB8 0 / 1 / 2");
  static constexpr int LK2 = lk2_of<C>::v, K2 = 1 << LK2;  // stage-2 K (= K unless the LK2 opt-in)
  static_assert(LK2 <= C::LK && (LK2 == C::LK || C::S == 2), "LK2: S 2 only, LK2 <= LK");
  static constexpr int ST = 16 * C::SUB, TENT = K + (C::S - 1) * K2;  // table entries per replica (stage 0, stage 2)
  static constexpr bool IV = C::AG == 2;  // AG2: interleaved K / V rows of 256 B, stage stride 64 KB
  static_assert(!IV || (C::RK * EB == 128 && C::RV * EB == 128), "AG2: R x entry bytes must be 128 per side");
  static_assert(C::AG == 0 || C::LK <= 8, "AG: 8-bit code bytes");
  static constexpr int TK1 = IV ? (C::S - 1) * 65536 + (C::S == 2 ? K2 : K) * 256 : TENT * EB * C::RK,
                       TV1 = IV ? 0 : TENT * EB * C::RV;
  static constexpr int LRE_K = __builtin_ctz(C::RK * EB), LRE_V = __builtin_ctz(C::RV * EB);  // log2 entry stride (AG1)
  static constexpr int RING_OFF = (TK1 + TV1 + 15) / 16 * 16;
  static constexpr int PL = ST * CBT, SIDEB = C::S * PL, UNIT = C::STG * 2 * SIDEB;
  static constexpr int RING = C::LD ? 0 : C::NW * UNIT;
  static constexpr int RSTR = C::RS ? 157 : 128;
  static constexpr int MERGE = C::NW * (4 * RSTR + 8) * 4;
  static constexpr int QB = (C::QP || C::E0) ? 4 * 128 * 4 : 0;
  static constexpr int REG0 = RING > MERGE ? RING : MERGE;
  static constexpr int REG = REG0 > QB ? REG0 : QB;
  static constexpr int QMU_OFF = RING_OFF + (REG + 15) / 16 * 16;  // 4 floats qmu + 1 int ticket
  // e11px region (only with CB8 / ACC16 / QS, else BYTES as before): QS q fragments [NQF / 2][32 lanes] uint2, then
  // with E0 1 the fp32 q [4][128] of the block-mean dot
  static constexpr bool NEWX = C::CB8 || C::ACC16 || C::QS;
  static constexpr int NQF = C::CB8 == 2 ? 8 : (NSV / 4) * (NH / 2) * 2;  // q fragment words per lane
  static constexpr int QSF_OFF = QMU_OFF + 32;
  static constexpr int QSE_OFF = QSF_OFF + (C::QS ? NQF * 32 * 4 : 0);
  static constexpr int EXT_END = QSE_OFF + (C::QS && C::E0 == 1 ? 4 * 128 * 4 : 0);
  static constexpr int BYTES = NEWX ? (EXT_END + 15) / 16 * 16 : QMU_OFF + 32;  // + 16 B per chunk block for E0b (runtime size, at QMB_OFF)
  static constexpr int QMB_OFF = BYTES;
  static constexpr int NBK = NSV / 4;                               // K code bytes of a lane per token row
  static constexpr int NV = 16 / C::D > 0 ? 16 / C::D : 1, NBV = NV;  // V sub-vectors (bytes) of a lane per token
};

template <int NB>
struct CW {
  uint32_t w[NB >= 4 ? NB / 4 : 1];
};
template <int NB, bool G>
__device__ __forceinline__ CW<NB> ldc(const uint8_t* p) {  // G: global (read-only path)
  CW<NB> r;
  if constexpr (NB == 1) r.w[0] = G ? (uint32_t)__ldg(p) : (uint32_t)*p;
  else if constexpr (NB == 2)
    r.w[0] = G ? (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p)) : *reinterpret_cast<const uint16_t*>(p);
  else if constexpr (NB == 4)
    r.w[0] = G ? __ldg(reinterpret_cast<const unsigned int*>(p)) : *reinterpret_cast<const uint32_t*>(p);
  else if constexpr (NB == 8) {
    const uint2 v = G ? __ldg(reinterpret_cast<const uint2*>(p)) : *reinterpret_cast<const uint2*>(p);
    r.w[0] = v.x; r.w[1] = v.y;
  } else {
    const uint4 v = G ? __ldg(reinterpret_cast<const uint4*>(p)) : *reinterpret_cast<const uint4*>(p);
    r.w[0] = v.x; r.w[1] = v.y; r.w[2] = v.z; r.w[3] = v.w;
  }
  return r;
}
template <int NB, int KK>
__device__ __forceinline__ uint32_t cext(const CW<NB>& c, int i) {  // 8-bit code i
  const int b = i * 8;
  return (c.w[b >> 5] >> (b & 31)) & (KK - 1);
}

// codeword (stage s, code e) of a replicated fp16 table -> NH half2 words
template <class C, int R>
__device__ __forceinline__ void cw(const uint8_t* tab, uint32_t tab32, int s, uint32_t e, int r, uint32_t* h) {
  using L = VL<C>;
  if constexpr (C::A32) {
    const uint32_t ad = tab32 + (((uint32_t)(s * L::K) + e) * (uint32_t)R + (uint32_t)r) * (uint32_t)L::EB;
    if constexpr (L::EB == 4) {
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(h[0]) : "r"(ad));
    } else if constexpr (L::EB == 8) {
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(h[0]), "=r"(h[1]) : "r"(ad));
    } else {
#pragma unroll
      for (int i = 0; i < L::EB / 16; i++)
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(h[4 * i]), "=r"(h[4 * i + 1]), "=r"(h[4 * i + 2]), "=r"(h[4 * i + 3])
                     : "r"(ad + 16 * i));
    }
  } else {
    const uint8_t* p = tab + ((size_t)(s * L::K + e) * R + r) * L::EB;
    if constexpr (L::EB == 4) {
      h[0] = *reinterpret_cast<const uint32_t*>(p);
    } else if constexpr (L::EB == 8) {
      const uint2 v = *reinterpret_cast<const uint2*>(p);
      h[0] = v.x; h[1] = v.y;
    } else {
#pragma unroll
      for (int i = 0; i < L::EB / 16; i++) {
        const uint4 v = *reinterpret_cast<const uint4*>(p + 16 * i);
        h[4 * i] = v.x; h[4 * i + 1] = v.y; h[4 * i + 2] = v.z; h[4 * i + 3] = v.w;
      }
    }
  }
}

// AG >= 1 / AB 1-2: codeword of code byte j of word w (stage s) -> NH half2 words. tab = the dynamic smem start (tables
// at offset 0), boff = per-lane byte offset (replica r EB, + 128 for V with AG2; < 256). Plain C++ loads on smem + offset:
// the smem base folds into the LDS address operand, so AG2 is one PRMT per code (offset byte 1 := code byte) and needs no
// alignment of the shared window. SPLIT (KL): one 32-bit load per half2 word.
template <class C, int LRE, bool SPLIT>
__device__ __forceinline__ void cwa(const uint8_t* tab, uint32_t boff, uint32_t w, int j, int s, uint32_t* h) {
  using L = VL<C>;
  if constexpr (C::AB == 1 || C::AB == 2) {
    // AB1 keeps the code unpack of the path it ablates (AG0: shift and mask as cext, AG >= 1: PRMT)
    const uint32_t e = C::AB == 2 ? 0x3c003c00u
                       : (C::AG ? __byte_perm(w, 0u, 0x4440u | (uint32_t)j) : (w >> (8 * j)) & (uint32_t)(L::K - 1));
#pragma unroll
    for (int q = 0; q < L::NH; q++) h[q] = e;
  } else {
    uint32_t off;
    if constexpr (C::AG == 2) off = __byte_perm(w, boff, 0x7604u | ((uint32_t)j << 4));
    else off = boff + (__byte_perm(w, 0u, 0x4440u | (uint32_t)j) << LRE);
    constexpr int SOFF = C::AG == 2 ? 65536 : L::K << LRE;
    const uint8_t* p = tab + off + s * SOFF;
    if constexpr (SPLIT) {
#pragma unroll
      for (int q = 0; q < L::NR; q++) h[q] = *reinterpret_cast<const uint32_t*>(p + 4 * q);
    } else if constexpr (L::EB == 4) {
      h[0] = *reinterpret_cast<const uint32_t*>(p);
    } else if constexpr (L::EB == 8) {
      const uint2 v = *reinterpret_cast<const uint2*>(p);
      h[0] = v.x; h[1] = v.y;
    } else {
#pragma unroll
      for (int i = 0; i < L::EB / 16; i++) {
        const uint4 v = *reinterpret_cast<const uint4*>(p + 16 * i);
        h[4 * i] = v.x; h[4 * i + 1] = v.y; h[4 * i + 2] = v.z; h[4 * i + 3] = v.w;
      }
    }
  }
}

// q (row r < 4 of KV head h, channel c) after RoPE (bf16 rounding as the reference) x qk_scale; Level 2 range reduction
template <int RG = 0>  // RG: query position qctx (QPOS[b]); else a.ctx (the original code)
__device__ __forceinline__ float qval(const Args& a, int b, int h, int r, int c, int qctx) {
  constexpr int D = 128, G = 4;
  const __nv_bfloat16* qr = a.qkv + (size_t)b * a.sq_r + (size_t)(h * G + r) * D;
  const float q0 = __bfloat162float(qr[c]), qp = __bfloat162float(qr[(c + D / 2) % D]);
  const double ang = (double)__fmul_rn((float)(RG ? qctx : a.ctx), a.invf[c % (D / 2)]);
  const double k2 = rint(ang * 0.15915494309189535);
  const float rr = (float)fma(-k2, 2.4492935982947064e-16, fma(-k2, 6.283185307179586, ang));
  float sn, cs;
  __sincosf(rr, &sn, &cs);
  return __bfloat162float(__float2bfloat16(q0 * cs + (c < D / 2 ? -1.f : 1.f) * qp * sn)) * a.qk_scale;
}

template <class C>
__global__ void __launch_bounds__(C::NW * 32, C::OC) __maxnreg__(C::MB) vq4(Args a) {
  using L = VL<C>;
  constexpr int D = 128, G = 4, BM = 16, NW = C::NW, S = C::S, STG = C::STG, SUB = C::SUB, ST = L::ST;
  constexpr int NSB = C::JS ? SUB : 1, NBK = L::NBK, NBV = L::NBV, NV = L::NV, K = L::K;
  extern __shared__ __align__(16) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  constexpr int RG = rg_of<C>::v;
  static_assert(RG == 0 || (!C::PS && !C::FC && C::E0 != 2), "RG: no PS / FC / E0b");
  const int n0 = a.ctx + 1, Bn = a.BH / a.HKV, NBLK = a.T / 128;
  int w_begin = 0, w_end = 1;
  if constexpr (C::PS) {
    const long W = (long)a.BH * a.splits;
    w_begin = (int)(blockIdx.x * W / gridDim.x);
    w_end = (int)((blockIdx.x + 1) * W / gridDim.x);
  }
  uint8_t* tk = smem;
  uint8_t* tv = smem + L::TK1;
  const uint32_t tk32 = s2u(tk), tv32 = s2u(tv);
  float* qs = reinterpret_cast<float*>(smem + L::RING_OFF);
  float* qmus = reinterpret_cast<float*>(smem + L::QMU_OFF);
  int* tick = reinterpret_cast<int*>(smem + L::QMU_OFF + 16);
  const int rk = lane % C::RK, rv = lane % C::RV;
  constexpr bool GA = C::AG > 0 || C::AB == 1 || C::AB == 2;  // gathers through cwa()
  // AG: per-lane byte offsets of the K / V tables (relative to smem; hoisted out of the token loop)
  const uint32_t bok = (uint32_t)(rk * L::EB), bov = (uint32_t)(rv * L::EB) + (L::IV ? 128u : (uint32_t)L::TK1);
  int cur_h = -1;
#pragma unroll 1
  for (int wi_ = w_begin; wi_ < w_end; ++wi_) {
    int bh, sp, b, h;
    if constexpr (C::PS) {
      sp = wi_ % a.splits;
      const int tt = wi_ / a.splits;
      b = tt % Bn;
      h = tt / Bn;
      bh = b * a.HKV + h;
      __syncthreads();  // previous item done with tables / smem regions / ticket
    } else {
      bh = blockIdx.x;
      sp = blockIdx.y;
      b = bh / a.HKV;
      h = bh % a.HKV;
    }
    // RG: range [rlo, n) of sequence b, tiles from rbase = rlo rounded down to a score group (16 NSB tokens; tokens in
    // [rbase, rlo) are masked), q at QPOS[b]; else [0, ctx], q at ctx
    const int qctx = RG ? a.QPOS[b] : 0;
    const int rlo = RG ? a.LO[b] : 0;
    const int rbase = RG ? (rlo & ~(16 * NSB - 1)) : 0;
    const int n = RG ? (a.HI[b] > rlo ? a.HI[b] : rbase) : n0;  // RG empty range: no tiles (no all-masked group)
    // ---- tables -> smem (replica r of entry e at (e R + r) EB)
    if (h != cur_h) {
      cur_h = h;
      if constexpr (L::IV) {  // AG2: entry e of stage s: K replicas at s 64K + e 256, V replicas at + 128
        auto fill2 = [&](const uint8_t* gs, int side, auto Rc) {
          constexpr int R = decltype(Rc)::value;
          for (int i = threadIdx.x; i < L::TENT * R; i += NW * 32) {
            const int se = i / R, r = i % R, s_ = se / K, e = se % K;
            uint8_t* dst = smem + s_ * 65536 + e * 256 + side * 128 + r * L::EB;
            if constexpr (L::EB == 4) {
              *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(gs + se * 4);
            } else if constexpr (L::EB == 8) {
              *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(gs + se * 8);
            } else {
#pragma unroll
              for (int j = 0; j < L::EB / 16; j++)
                *reinterpret_cast<uint4*>(dst + 16 * j) = *reinterpret_cast<const uint4*>(gs + se * L::EB + 16 * j);
            }
          }
        };
        fill2(a.kt + (size_t)h * L::TENT * L::EB, 0, std::integral_constant<int, C::RK>{});
        fill2(a.vt + (size_t)h * L::TENT * L::EB, 1, std::integral_constant<int, C::RV>{});
      } else {
      auto fill = [&](const uint8_t* gs, uint8_t* dst, auto Rc) {
        constexpr int R = decltype(Rc)::value;
        if constexpr (C::TF) {
          for (int i = threadIdx.x; i < L::TENT * R; i += NW * 32) {
            const int se = i / R, r = i % R;
            if constexpr (L::EB == 4) {
              *reinterpret_cast<uint32_t*>(dst + (se * R + r) * 4) = *reinterpret_cast<const uint32_t*>(gs + se * 4);
            } else if constexpr (L::EB == 8) {
              *reinterpret_cast<uint2*>(dst + (se * R + r) * 8) = *reinterpret_cast<const uint2*>(gs + se * 8);
            } else {
#pragma unroll
              for (int j = 0; j < L::EB / 16; j++)
                *reinterpret_cast<uint4*>(dst + (se * R + r) * L::EB + 16 * j) =
                    *reinterpret_cast<const uint4*>(gs + se * L::EB + 16 * j);
            }
          }
        } else {
          constexpr int W4 = L::EB / 4;
          const uint32_t* g4 = reinterpret_cast<const uint32_t*>(gs);
          uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
          for (int i = threadIdx.x; i < L::TENT * W4 * R; i += NW * 32) {
            const int w = i % W4, r = (i / W4) % R, se = i / (W4 * R);
            d4[(se * R + r) * W4 + w] = g4[se * W4 + w];
          }
        }
      };
      fill(a.kt + (size_t)h * L::TENT * L::EB, tk, std::integral_constant<int, C::RK>{});
      fill(a.vt + (size_t)h * L::TENT * L::EB, tv, std::integral_constant<int, C::RV>{});
      }
    }
    // ---- q: fragments (K-as-A channel order, as vqgen.cuh), q . MUK' (SC, no E0), the E0 q values
    auto sdk = [&](int c) { return C::SC ? a.SDK[h * D + c] : 1.f; };
    constexpr bool QSM = C::QP || C::E0;
    if constexpr (QSM) {
      for (int i = threadIdx.x; i < 4 * D; i += NW * 32) qs[i] = qval<RG>(a, b, h, i >> 7, i & 127, qctx) * sdk(i & 127);
      __syncthreads();
    }
    uint32_t qa[8][2];
    float qmu_l = 0.f;  // lane partial of q . MUK' (head g, the lane's 32 channels)
    float qsc2[2] = {1.f, 1.f};  // CB8 2: fp8 q scale of heads 2 t, 2 t + 1 (score columns of this lane)
    const float skk = C::CB8 ? a.CBS[2 * h] : 1.f;  // CB8: K table scale, folded into the q fragments only
    if constexpr (C::CB8 != 2) {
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
            if constexpr (C::QP) x = qs[g * D + c];
            else x = qval<RG>(a, b, h, g, c, qctx) * sdk(c);
            if constexpr (C::SC && !C::E0) qmu_l += x * a.MUK[h * D + c];
          }
          v[e4] = C::CB8 ? x * skk : x;
        }
        qa[u * (L::NH / 2) + kk][0] = pack_h2(v[0], v[1]);
        qa[u * (L::NH / 2) + kk][1] = pack_h2(v[2], v[3]);
      }
    } else {
      // CB8 2: the lane's 32 channels t 32 .. t 32 + 31 of head g as one byte stream (byte i of mma m = channel
      // t 32 + 8 m + i, the order of the gathered codeword bytes); e4m3 with the head's scale amax / 448
      float xv[32], am = 0.f;
#pragma unroll
      for (int bi = 0; bi < 32; bi++) {
        const int c = t * 32 + bi;
        float x = 0.f;
        if (g < G) {
          if constexpr (C::QP) x = qs[g * D + c];
          else x = qval<RG>(a, b, h, g, c, qctx) * sdk(c);
          if constexpr (C::SC && !C::E0) qmu_l += x * a.MUK[h * D + c];
        }
        xv[bi] = x * skk;
        am = fmaxf(am, fabsf(xv[bi]));
      }
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      const float qsc = am > 0.f ? am * (1.f / 448.f) : 1.f, iq = 1.f / qsc;
#pragma unroll
      for (int m = 0; m < 4; m++) {
        qa[m][0] = pack_e4(xv[8 * m] * iq, xv[8 * m + 1] * iq, xv[8 * m + 2] * iq, xv[8 * m + 3] * iq);
        qa[m][1] = pack_e4(xv[8 * m + 4] * iq, xv[8 * m + 5] * iq, xv[8 * m + 6] * iq, xv[8 * m + 7] * iq);
      }
      qsc2[0] = __shfl_sync(0xffffffffu, qsc, (2 * t) * 4);
      qsc2[1] = __shfl_sync(0xffffffffu, qsc, (2 * t + 1) * 4);
    }
    if constexpr (C::QS) {  // fragments to smem (same in every warp: warp 0 writes); E0a q copy (qs is the ring later)
      if (warp == 0) {
#pragma unroll
        for (int i = 0; i < L::NQF / 2; i++)
          *reinterpret_cast<uint2*>(smem + L::QSF_OFF + (i * 32 + lane) * 8) = make_uint2(qa[i][0], qa[i][1]);
      }
      if constexpr (C::E0 == 1) {
        for (int i = threadIdx.x; i < 4 * D; i += NW * 32) reinterpret_cast<float*>(smem + L::QSE_OFF)[i] = qs[i];
      }
    }
    const uint32_t qsf32 = s2u(smem + L::QSF_OFF), qse32 = s2u(smem + L::QSE_OFF);
    auto qfr = [&](int i) -> uint2 {  // q fragment i (registers, or QS: smem)
      if constexpr (C::QS) return lds64v(qsf32 + (uint32_t)(i * 32 + lane) * 8u);
      else return make_uint2(qa[i][0], qa[i][1]);
    };
    if constexpr (C::SC && !C::E0) {
      qmu_l += __shfl_xor_sync(0xffffffffu, qmu_l, 1);
      qmu_l += __shfl_xor_sync(0xffffffffu, qmu_l, 2);
      if (warp == 0 && t == 0 && g < G) qmus[g] = qmu_l;
    }
    if constexpr (C::E0 == 2) {  // E0b: q . MBK'_b for every block of this chunk (thread per (block, q-head))
      float* qmbs = reinterpret_cast<float*>(smem + L::QMB_OFF);
      const int bs_ = sp * a.chunk, be_ = min(bs_ + a.chunk, n);
      const int b0 = bs_ >> 7, nbl = be_ > bs_ ? ((be_ - 1) >> 7) - b0 + 1 : 0;
      for (int i = threadIdx.x; i < nbl * 4; i += NW * 32) {
        const int j = i >> 2, r = i & 3;
        const uint4* mk = reinterpret_cast<const uint4*>(a.MBK + ((size_t)bh * NBLK + b0 + j) * D);
        const float* qr = qs + r * D;
        float acc_ = 0.f;
#pragma unroll 4
        for (int w = 0; w < D / 8; w++) {
          const uint4 u4 = mk[w];
          const __half2* hh = reinterpret_cast<const __half2*>(&u4);
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const float2 f = __half22float2(hh[k]);
            acc_ += qr[8 * w + 2 * k] * f.x + qr[8 * w + 2 * k + 1] * f.y;
          }
        }
        qmbs[i] = acc_;
      }
    }
    float qe[4][4];  // E0a: q (4 heads) of channels 4 lane .. 4 lane + 3
    if constexpr (C::E0 == 1 && !C::QS) {
#pragma unroll
      for (int r = 0; r < 4; r++)
#pragma unroll
        for (int k = 0; k < 4; k++) qe[r][k] = qs[r * D + 4 * lane + k];
    }
    __syncthreads();
    // ---- token range of this warp: tile i starts at u0 + i * TSTEP
    const int bstart = rbase + sp * a.chunk, bend = min(bstart + a.chunk, n);
    int u0, uend, TSTEP, nst;
    constexpr int TPB = 128 / ST;  // E0b + IL: tiles per 128-token block
    if constexpr (C::IL && C::E0 == 2) {
      u0 = bstart;
      uend = bend;
      TSTEP = ST;
      const int nbt = (bend - bstart + 127) / 128;
      const int nbw = nbt > warp ? (nbt - warp + NW - 1) / NW : 0;
      nst = nbw * TPB;
    } else if constexpr (C::IL) {
      u0 = bstart + warp * ST;
      uend = bend;
      TSTEP = NW * ST;
      nst = u0 < uend ? (uend - u0 + TSTEP - 1) / TSTEP : 0;
    } else {
      const int wchunk = a.chunk / NW;
      u0 = bstart + warp * wchunk;
      uend = min(u0 + wchunk, n);
      TSTEP = ST;
      nst = u0 < uend ? (uend - u0 + ST - 1) / ST : 0;
    }
    auto tst = [&](int i) {  // start token of this warp's tile i
      if constexpr (C::IL && C::E0 == 2) return bstart + ((i / TPB) * NW + warp) * 128 + (i % TPB) * ST;
      else return u0 + TSTEP * i;
    };
    const size_t plane = (size_t)a.BH * a.T * L::CBT;
    const uint8_t* gk = a.kp + (size_t)bh * a.T * L::CBT;
    const uint8_t* gv = a.vp + (size_t)bh * a.T * L::CBT;
    uint8_t* ring = smem + L::RING_OFF + warp * L::UNIT;
    auto issue = [&](int i) {
      if constexpr (!C::LD && C::AB != 4) {
        if (i < nst) {
          const int t0 = tst(i), slot = i % STG;
#pragma unroll
          for (int s = 0; s < S; s++)
#pragma unroll
            for (int sb = 0; sb < SUB; sb++) {
              const int tt0 = t0 + 16 * sb;
              const int c = lane;  // 16-byte chunks of a 16-token piece: CBT (<= 32)
              if (c < L::CBT) {
                const int ok = tt0 < uend ? 16 : 0;
                const size_t goff = s * plane + ((size_t)bh * a.T + tt0) * L::CBT + c * 16;
                uint8_t* dk = ring + (slot * 2 + 0) * L::SIDEB + s * L::PL + sb * 16 * L::CBT + c * 16;
                uint8_t* dv = ring + (slot * 2 + 1) * L::SIDEB + s * L::PL + sb * 16 * L::CBT + c * 16;
                cp16(dk, a.kp + (ok ? goff : 0), ok);
                cp16(dv, a.vp + (ok ? goff : 0), ok);
              }
            }
        }
        cp_commit();
      }
    };
    // register code buffers (LD): [SUB][S][row 2] K, [SUB][S][token 4] V
    CW<NBK> nk[C::LD ? SUB : 1][S][2];
    CW<NBV> nv[C::LD ? SUB : 1][S][4];
    auto gload = [&](int i) {
      if constexpr (C::LD && C::AB != 4) {
        const int t0 = tst(i);
#pragma unroll
        for (int sb = 0; sb < SUB; sb++)
#pragma unroll
          for (int s = 0; s < S; s++) {
            if (t0 + 16 * sb >= uend) {  // past the range (may be past the plane end)
              if constexpr (C::AG > 0) {  // AG takes raw code bytes (no & (K - 1)): give skipped tiles code 0
#pragma unroll
                for (int q = 0; q < (NBK >= 4 ? NBK / 4 : 1); q++) nk[sb][s][0].w[q] = nk[sb][s][1].w[q] = 0u;
#pragma unroll
                for (int ti = 0; ti < 4; ti++)
#pragma unroll
                  for (int q = 0; q < (NBV >= 4 ? NBV / 4 : 1); q++) nv[sb][s][ti].w[q] = 0u;
              }
              continue;
            }
            const uint8_t* pk = gk + s * plane + (size_t)(t0 + 16 * sb) * L::CBT;
            const uint8_t* pv = gv + s * plane + (size_t)(t0 + 16 * sb) * L::CBT;
            nk[sb][s][0] = ldc<NBK, true>(pk + g * L::CBT + t * NBK);
            nk[sb][s][1] = ldc<NBK, true>(pk + (g + 8) * L::CBT + t * NBK);
#pragma unroll
            for (int ti = 0; ti < 4; ti++)
              nv[sb][s][ti] = ldc<NBV, true>(pv + (2 * t + (ti & 1) + 8 * (ti >> 1)) * L::CBT + g * NBV);
          }
      }
    };
    if constexpr (C::LD) {
      if (nst > 0) gload(0);
    } else {
#pragma unroll
      for (int i = 0; i < STG - 1; i++) issue(i);
    }
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    uint32_t acch[8][2];  // ACC16: [m][0] = half2 (row g: heads 2 t, 2 t + 1), [m][1] = row g + 8
    if constexpr (C::ACC16) {
#pragma unroll
      for (int i = 0; i < 8; i++) acch[i][0] = acch[i][1] = 0u;
    }
    const float svv = C::CB8 ? a.CBS[2 * h + 1] : 1.f;  // CB8: V table scale (merge), 1 / sv for the E0 term
    float m_i[2] = {-INFINITY, -INFINITY}, l_i[2] = {0.f, 0.f};
    float psv[2] = {0.f, 0.f}, qmb[2] = {0.f, 0.f};
    int cur_blk = -1;
    uint4 mvr0 = make_uint4(0, 0, 0, 0), mvr1 = mvr0;  // E0b: MBV'_b of the current block, loaded at block entry
    auto vflush = [&]() {  // E0: (sum p over the block) MBV'_b into the accumulator
      float ps[2] = {psv[0], psv[1]};
#pragma unroll
      for (int e = 0; e < 2; e++)
#pragma unroll
        for (int sh = 4; sh <= 16; sh *= 2) ps[e] += __shfl_xor_sync(0xffffffffu, ps[e], sh);
      if constexpr (C::CB8) {
        ps[0] *= 1.f / svv;
        ps[1] *= 1.f / svv;
      }
      uint4 w0, w1;
      if constexpr (C::E0 == 2) {
        w0 = mvr0;
        w1 = mvr1;
      } else {
        const __half* mv = a.MBV + ((size_t)bh * NBLK + cur_blk) * D + 16 * g;
        w0 = *reinterpret_cast<const uint4*>(mv);
        w1 = *reinterpret_cast<const uint4*>(mv + 8);
      }
      const __half2* h0 = reinterpret_cast<const __half2*>(&w0);
      const __half2* h1 = reinterpret_cast<const __half2*>(&w1);
#pragma unroll
      for (int m = 0; m < 8; m++) {
        const float x0 = (m & 1) ? __high2float(h0[m >> 1]) : __low2float(h0[m >> 1]);
        const float x1 = (m & 1) ? __high2float(h1[m >> 1]) : __low2float(h1[m >> 1]);
        if constexpr (C::ACC16) {
          float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acch[m][0]));
          float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acch[m][1]));
          acch[m][0] = pack_h2(f0.x + ps[0] * x0, f0.y + ps[1] * x0);
          acch[m][1] = pack_h2(f1.x + ps[0] * x1, f1.y + ps[1] * x1);
        } else {
        acc[m][0] += ps[0] * x0;
        acc[m][1] += ps[1] * x0;
        acc[m][2] += ps[0] * x1;
        acc[m][3] += ps[1] * x1;
        }
      }
      psv[0] = psv[1] = 0.f;
    };
    auto kblock = [&](int blk) {  // E0: q . MBK'_b for the 4 heads; lane keeps heads 2t, 2t + 1
      const __half* mk = a.MBK + ((size_t)bh * NBLK + blk) * D + 4 * lane;
      const uint2 w = *reinterpret_cast<const uint2*>(mk);
      const __half2* hh = reinterpret_cast<const __half2*>(&w);
      const float m0 = __low2float(hh[0]), m1 = __high2float(hh[0]), m2 = __low2float(hh[1]), m3 = __high2float(hh[1]);
      float p[4];
#pragma unroll
      for (int r = 0; r < 4; r++) {
        if constexpr (C::QS) {
          const float4 qq = lds128fv(qse32 + (uint32_t)(r * D + 4 * lane) * 4u);
          p[r] = qq.x * m0 + qq.y * m1 + qq.z * m2 + qq.w * m3;
        } else
        p[r] = qe[r][0] * m0 + qe[r][1] * m1 + qe[r][2] * m2 + qe[r][3] * m3;
#pragma unroll
        for (int sh = 1; sh <= 16; sh *= 2) p[r] += __shfl_xor_sync(0xffffffffu, p[r], sh);
      }
      qmb[0] = (t & 1) ? p[2] : p[0];
      qmb[1] = (t & 1) ? p[3] : p[1];
    };
#pragma unroll 1
    for (int i = 0; i < nst; i++) {
      CW<NBK> ck_[C::LD ? SUB : 1][S][2];
      CW<NBV> cv_[C::LD ? SUB : 1][S][4];
      int slot = 0;
      if constexpr (C::LD) {
#pragma unroll
        for (int sb = 0; sb < SUB; sb++)
#pragma unroll
          for (int s = 0; s < S; s++) {
            ck_[sb][s][0] = nk[sb][s][0];
            ck_[sb][s][1] = nk[sb][s][1];
#pragma unroll
            for (int ti = 0; ti < 4; ti++) cv_[sb][s][ti] = nv[sb][s][ti];
          }
        if (i + 1 < nst) gload(i + 1);
      } else {
        __syncwarp();
        issue(i + STG - 1);
        cp_wait<STG - 1>();
        __syncwarp();
        slot = i % STG;
      }
      auto kcodes = [&](int sb, int s, int rw) -> CW<NBK> {
        if constexpr (C::AB == 4) {  // register code words, new every iteration (1 LOP3 per word, masked to K - 1)
          constexpr uint32_t abm = 0x01010101u * (uint32_t)(K - 1);
          const uint32_t abr = (((uint32_t)lane * 0x2545F491u) ^ ((uint32_t)i * 0x9E3779B9u)) & abm;
          auto syn = [&](int idx) { return abr ^ ((0x6D2B79F5u * (uint32_t)(idx + 1)) & abm); };
          CW<NBK> r_;
#pragma unroll
          for (int q = 0; q < (NBK >= 4 ? NBK / 4 : 1); q++) r_.w[q] = syn(((sb * S + s) * 2 + rw) * 4 + q) & (NBK >= 4 ? ~0u : (1u << (8 * NBK)) - 1);
          return r_;
        } else if constexpr (C::LD) return ck_[sb][s][rw];
        else
          return ldc<NBK, false>(ring + (slot * 2 + 0) * L::SIDEB + s * L::PL + sb * 16 * L::CBT +
                                 (g + 8 * rw) * L::CBT + t * NBK);
      };
      auto vcodes = [&](int sb, int s, int ti) -> CW<NBV> {
        if constexpr (C::AB == 4) {
          constexpr uint32_t abm = 0x01010101u * (uint32_t)(K - 1);
          const uint32_t abr = (((uint32_t)lane * 0x2545F491u) ^ ((uint32_t)i * 0x9E3779B9u)) & abm;
          auto syn = [&](int idx) { return abr ^ ((0x6D2B79F5u * (uint32_t)(idx + 1)) & abm); };
          CW<NBV> r_;
#pragma unroll
          for (int q = 0; q < (NBV >= 4 ? NBV / 4 : 1); q++) r_.w[q] = syn(64 + ((sb * S + s) * 4 + ti) * 4 + q) & (NBV >= 4 ? ~0u : (1u << (8 * NBV)) - 1);
          return r_;
        } else if constexpr (C::LD) return cv_[sb][s][ti];
        else
          return ldc<NBV, false>(ring + (slot * 2 + 1) * L::SIDEB + s * L::PL + sb * 16 * L::CBT +
                                 (2 * t + (ti & 1) + 8 * (ti >> 1)) * L::CBT + g * NBV);
      };
#pragma unroll
      for (int sb0 = 0; sb0 < SUB; sb0 += NSB) {
        const int tg0 = tst(i) + 16 * sb0;
        if (tg0 >= uend) break;
        // ---- scores of the NSB tiles: s4[j][2 r + e] = (token g + 8 r, head 2 t + e)
        float s4[NSB][4];
#pragma unroll
        for (int j = 0; j < NSB; j++) {
          s4[j][0] = s4[j][1] = s4[j][2] = s4[j][3] = 0.f;
          const int sb = sb0 + j;
          CW<NBK> k0[S], k1[S];
#pragma unroll
          for (int s = 0; s < S; s++) {
            k0[s] = kcodes(sb, s, 0);
            k1[s] = kcodes(sb, s, 1);
            if constexpr (C::AB == 2) {
#pragma unroll
              for (int q = 0; q < (NBK >= 4 ? NBK / 4 : 1); q++) {
                pin(k0[s].w[q]);
                pin(k1[s].w[q]);
              }
            }
          }
          auto gk = [&](const CW<NBK>& cw_, int u, int s, uint32_t* raw) {  // stored words of K codeword u
            if constexpr (GA) cwa<C, L::LRE_K, (bool)C::KL>(smem, bok, cw_.w[u >> 2], u & 3, s, raw);
            else cw<C, C::RK>(tk, tk32, s, cext<NBK, K>(cw_, u), rk, raw);
          };
          if constexpr (C::CB8 == 2) {
            // fp8 QK^T (m16n8k32): mma m = bytes 8 m .. 8 m + 7 of the lane's channel stream; a0 / a2 = row g bytes
            // 8 m .. + 3 / + 4 .. + 7, a1 / a3 = row g + 8 (d4: codewords u = 2 m, 2 m + 1; d8: codeword m, words 0 / 1)
#pragma unroll
            for (int s = 0; s < S; s++)
#pragma unroll
              for (int m = 0; m < 4; m++) {
                uint32_t r0[2], r1[2];
                if constexpr (C::D == 4) {
#pragma unroll
                  for (int hh = 0; hh < 2; hh++) {
                    gk(k0[s], 2 * m + hh, s, &r0[hh]);
                    gk(k1[s], 2 * m + hh, s, &r1[hh]);
                  }
                } else {
                  gk(k0[s], m, s, r0);
                  gk(k1[s], m, s, r1);
                }
                const uint2 qf = qfr(m);
                mma16832e4(s4[j], r0[0], r1[0], r0[1], r1[1], qf.x, qf.y);
              }
#pragma unroll
            for (int q = 0; q < 4; q++) s4[j][q] *= qsc2[q & 1];
          } else {
#pragma unroll
          for (int u = 0; u < L::NSV / 4; u++) {
            uint32_t h0[L::NH], h1[L::NH];
#pragma unroll
            for (int s = 0; s < S; s++) {
              uint32_t x0[L::NH], x1[L::NH];
              gk(k0[s], u, s, x0);
              gk(k1[s], u, s, x1);
              if constexpr (C::CB8) {  // fp8 words -> half2 (in place, from the top)
#pragma unroll
                for (int i = L::NR - 1; i >= 0; i--) {
                  const uint32_t w0 = x0[i], w1 = x1[i];
                  x0[2 * i] = e4h2(w0, 0);
                  x0[2 * i + 1] = e4h2(w0, 1);
                  x1[2 * i] = e4h2(w1, 0);
                  x1[2 * i + 1] = e4h2(w1, 1);
                }
              }
#pragma unroll
              for (int q = 0; q < L::NH; q++) {
                h0[q] = s == 0 ? x0[q] : hadd2u(h0[q], x0[q]);
                h1[q] = s == 0 ? x1[q] : hadd2u(h1[q], x1[q]);
              }
            }
            if constexpr (C::AB == 3) {
#pragma unroll
              for (int q = 0; q < L::NH; q++) {
                pin(h0[q]);
                pin(h1[q]);
              }
            } else {
#pragma unroll
            for (int kk = 0; kk < L::NH / 2; kk++) {
              const uint2 qf = qfr(u * (L::NH / 2) + kk);
              mma16816(s4[j], h0[2 * kk], h1[2 * kk], h0[2 * kk + 1], h1[2 * kk + 1], qf.x, qf.y);
            }
            }
          }
          }
        }
        // ---- E0: block of this group (groups never straddle a 128 boundary: chunk is a multiple of ST x NW)
        if constexpr (C::E0) {
          const int blk = tg0 >> 7;
          if (blk != cur_blk) {
            if (cur_blk >= 0) vflush();
            if constexpr (C::E0 == 2) {
              const float* qmbs = reinterpret_cast<const float*>(smem + L::QMB_OFF) + (blk - (bstart >> 7)) * 4;
              qmb[0] = qmbs[2 * (t & 1)];
              qmb[1] = qmbs[2 * (t & 1) + 1];
              const __half* mv = a.MBV + ((size_t)bh * NBLK + blk) * D + 16 * g;  // used at this block's flush
              mvr0 = __ldg(reinterpret_cast<const uint4*>(mv));
              mvr1 = __ldg(reinterpret_cast<const uint4*>(mv + 8));
            } else {
              kblock(blk);
            }
            cur_blk = blk;
          }
#pragma unroll
          for (int j = 0; j < NSB; j++) {
            s4[j][0] += qmb[0];
            s4[j][1] += qmb[1];
            s4[j][2] += qmb[0];
            s4[j][3] += qmb[1];
          }
        }
        // ---- mask (tokens >= uend) and online softmax over the NSB tiles
#pragma unroll
        for (int j = 0; j < NSB; j++) {
          const int t0 = tg0 + 16 * j;
          if (t0 + g >= uend) s4[j][0] = s4[j][1] = -INFINITY;
          if (t0 + 8 + g >= uend) s4[j][2] = s4[j][3] = -INFINITY;
          if constexpr (RG) {  // tokens before the range start (the first score group holds >= 1 token of the range)
            if (t0 + g < rlo) s4[j][0] = s4[j][1] = -INFINITY;
            if (t0 + 8 + g < rlo) s4[j][2] = s4[j][3] = -INFINITY;
          }
        }
        float p4[NSB][4];
        if constexpr (C::LZ) {
          bool need = false;
#pragma unroll
          for (int j = 0; j < NSB; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) need |= s4[j][q] > m_i[q & 1] + (C::ACC16 ? 0.f : 8.f);
          if (__any_sync(0xffffffffu, need)) {
            float alz[2];
#pragma unroll
            for (int e = 0; e < 2; e++) {
              float mx = -INFINITY;
#pragma unroll
              for (int j = 0; j < NSB; j++) mx = fmaxf(mx, fmaxf(s4[j][e], s4[j][2 + e]));
              mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
              mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
              mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
              const float mn = fmaxf(m_i[e], mx);
              const float al = fast_exp2(m_i[e] - mn);
              l_i[e] *= al;
              psv[e] *= al;
              if constexpr (C::ACC16) {
                alz[e] = al;
              } else {
#pragma unroll
              for (int m = 0; m < 8; m++) {
                acc[m][e] *= al;
                acc[m][2 + e] *= al;
              }
              }
              m_i[e] = mn;
            }
            if constexpr (C::ACC16) {
              const uint32_t a2 = pack_h2(alz[0], alz[1]);
#pragma unroll
              for (int m = 0; m < 8; m++) {
                acch[m][0] = hmul2u(acch[m][0], a2);
                acch[m][1] = hmul2u(acch[m][1], a2);
              }
            }
          }
#pragma unroll
          for (int j = 0; j < NSB; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
              p4[j][q] = fast_exp2(s4[j][q] - m_i[q & 1]);
              l_i[q & 1] += p4[j][q];
            }
        } else {
          float alpha[2];
#pragma unroll
          for (int e = 0; e < 2; e++) {
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < NSB; j++) mx = fmaxf(mx, fmaxf(s4[j][e], s4[j][2 + e]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            const float mn = fmaxf(m_i[e], mx);
            alpha[e] = fast_exp2(m_i[e] - mn);
            float ps = 0.f;
#pragma unroll
            for (int j = 0; j < NSB; j++) {
              p4[j][e] = fast_exp2(s4[j][e] - mn);
              p4[j][2 + e] = fast_exp2(s4[j][2 + e] - mn);
              ps += p4[j][e] + p4[j][2 + e];
            }
            l_i[e] = l_i[e] * alpha[e] + ps;
            m_i[e] = mn;
          }
          if (!__all_sync(0xffffffffu, alpha[0] == 1.f && alpha[1] == 1.f)) {
            if constexpr (C::ACC16) {
              const uint32_t a2 = pack_h2(alpha[0], alpha[1]);
#pragma unroll
              for (int m = 0; m < 8; m++) {
                acch[m][0] = hmul2u(acch[m][0], a2);
                acch[m][1] = hmul2u(acch[m][1], a2);
              }
            } else {
#pragma unroll
            for (int m = 0; m < 8; m++) {
              acc[m][0] *= alpha[0];
              acc[m][1] *= alpha[1];
              acc[m][2] *= alpha[0];
              acc[m][3] *= alpha[1];
            }
            }
            psv[0] *= alpha[0];
            psv[1] *= alpha[1];
          }
        }
        if constexpr (C::E0) {
#pragma unroll
          for (int j = 0; j < NSB; j++) {
            psv[0] += p4[j][0] + p4[j][2];
            psv[1] += p4[j][1] + p4[j][3];
          }
        }
        // ---- P . V per tile
#pragma unroll
        for (int j = 0; j < NSB; j++) {
          const int sb = sb0 + j;
          if (tg0 + 16 * j >= uend) break;
          const uint32_t P0 = pack_h2(p4[j][0], p4[j][2]), P1 = pack_h2(p4[j][1], p4[j][3]);
          const int src1 = (2 * t) * 4 + (g >> 1), src2 = (2 * t + 1) * 4 + (g >> 1);
          const uint32_t y1a = __shfl_sync(0xffffffffu, P0, src1), y1b = __shfl_sync(0xffffffffu, P1, src1);
          const uint32_t y2a = __shfl_sync(0xffffffffu, P0, src2), y2b = __shfl_sync(0xffffffffu, P1, src2);
          const uint32_t y1 = (g & 1) ? y1b : y1a, y2 = (g & 1) ? y2b : y2a;
          const uint32_t pb0 = __byte_perm(y1, y2, 0x5410u), pb1 = __byte_perm(y1, y2, 0x7632u);
          constexpr bool VR = C::CB8 && S == 1;  // CB8, one stage: raw fp8 words, converted at the mma
          uint32_t X[4][NV][VR ? L::NR : L::NH];
#pragma unroll
          for (int ti = 0; ti < 4; ti++) {
            CW<NBV> v0[S];
#pragma unroll
            for (int s = 0; s < S; s++) {
              v0[s] = vcodes(sb, s, ti);
              if constexpr (C::AB == 2) {
#pragma unroll
                for (int q = 0; q < (NBV >= 4 ? NBV / 4 : 1); q++) pin(v0[s].w[q]);
              }
            }
#pragma unroll
            for (int v = 0; v < NV; v++) {
#pragma unroll
              for (int s = 0; s < S; s++) {
                uint32_t x[L::NH];
                if constexpr (GA) cwa<C, L::LRE_V, false>(smem, bov, v0[s].w[v >> 2], v & 3, s, x);
                else cw<C, C::RV>(tv, tv32, s, cext<NBV, K>(v0[s], v), rv, x);
                if constexpr (VR) {
#pragma unroll
                  for (int q = 0; q < L::NR; q++) X[ti][v][q] = x[q];
                } else {
                if constexpr (C::CB8) {  // S 2: fp8 -> half2 per stage, then the stage sum in f16
#pragma unroll
                  for (int i = L::NR - 1; i >= 0; i--) {
                    const uint32_t w = x[i];
                    x[2 * i] = e4h2(w, 0);
                    x[2 * i + 1] = e4h2(w, 1);
                  }
                }
#pragma unroll
                for (int q = 0; q < L::NH; q++) X[ti][v][q] = s == 0 ? x[q] : hadd2u(X[ti][v][q], x[q]);
                }
              }
            }
          }
          if constexpr (C::AB == 3) {
#pragma unroll
            for (int ti = 0; ti < 4; ti++)
#pragma unroll
              for (int v = 0; v < NV; v++)
#pragma unroll
                for (int q = 0; q < L::NH; q++) pin(X[ti][v][q]);
          } else {
#pragma unroll
          for (int m = 0; m < 8; m++) {
            const int ca = m, cb = 8 + m;
            const uint32_t sel = (m & 1) ? 0x7632u : 0x5410u;
            auto W = [&](int ti, int c) {
              if constexpr (VR) return e4h2(X[ti][c / C::D][(c % C::D) / 4], ((c % C::D) / 2) & 1);
              else return X[ti][c / C::D][(c % C::D) / 2];
            };
            const uint32_t a0 = __byte_perm(W(0, ca), W(1, ca), sel), a1 = __byte_perm(W(0, cb), W(1, cb), sel);
            const uint32_t a2 = __byte_perm(W(2, ca), W(3, ca), sel), a3 = __byte_perm(W(2, cb), W(3, cb), sel);
            if constexpr (C::ACC16) mma16816h(acch[m], a0, a1, a2, a3, pb0, pb1);
            else mma16816(acc[m], a0, a1, a2, a3, pb0, pb1);
          }
          }
        }
      }
    }
    if constexpr (!C::LD) cp_wait<0>();
    if constexpr (C::E0) {
      if (cur_blk >= 0) vflush();  // warp-uniform
    }
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int sh = 4; sh <= 16; sh *= 2) l_i[r] += __shfl_xor_sync(0xffffffffu, l_i[r], sh);
    __syncthreads();
    // ---- merge the NW warp partials (fixed order)
    constexpr int RSTR = L::RSTR;
    auto ra = [&](int row, int d) { return row * RSTR + d + (C::RS ? 4 * (d >> 4) : 0); };
    float* mo = reinterpret_cast<float*>(smem + L::RING_OFF);
    float* mmx = mo + NW * 4 * RSTR;
    float* mls = mmx + NW * 4;
    if (t < 2) {
#pragma unroll
      for (int m = 0; m < 8; m++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          mo[ra(warp * 4 + 2 * t + e, 16 * g + m)] = C::ACC16 ? h2f(acch[m][0], e) : acc[m][e];
          mo[ra(warp * 4 + 2 * t + e, 16 * g + 8 + m)] = C::ACC16 ? h2f(acch[m][1], e) : acc[m][2 + e];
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
    for (int idx = threadIdx.x; idx < 4 * 128; idx += NW * 32) {
      const int r = idx >> 7, c = idx & 127;
      float M = -INFINITY;
#pragma unroll
      for (int wj = 0; wj < NW; wj++) M = fmaxf(M, mmx[wj * 4 + r]);
      const float Ms = M == -INFINITY ? 0.f : M;
      float o = 0.f, l = 0.f;
#pragma unroll
      for (int wj = 0; wj < NW; wj++) {
        const float al = fast_exp2(mmx[wj * 4 + r] - Ms);
        o += al * mo[ra(wj * 4 + r, c)];
        l += al * mls[wj * 4 + r];
      }
      if constexpr (C::CB8) o *= svv;  // fp8 V table scale (the E0 term was pre-divided by it)
      if constexpr (C::SC) {
        if constexpr (!C::E0) o += a.MUV[h * D + c] * l;
        o *= a.SDV[h * D + c];
      }
      const size_t oi = RG ? ((size_t)bh * a.SPT + a.OFF + sp) * BM + r : ((size_t)bh * a.splits + sp) * BM + r;
      a.OP[oi * D + c] = o;
      if (c == 0) {
        a.MP[oi] = (C::SC && !C::E0 && M != -INFINITY) ? M + qmus[r] : M;
        a.LP[oi] = l;
      }
    }
    // ---- E2c: the last block of this (b, head) merges the splits in fixed order
    if constexpr (C::FC) {
      __threadfence();
      __syncthreads();
      if (threadIdx.x == 0) *tick = atomicAdd(a.cnt + bh, 1);
      __syncthreads();
      if (*tick == a.splits - 1) {
        __threadfence();
        for (int idx = threadIdx.x; idx < 4 * 128; idx += NW * 32) {
          const int r = idx >> 7, c = idx & 127;
          float mx = -INFINITY;
          for (int s2 = 0; s2 < a.splits; s2++) mx = fmaxf(mx, __ldcg(a.MP + ((size_t)bh * a.splits + s2) * BM + r));
          float o = 0.f, den = 0.f;
          for (int s2 = 0; s2 < a.splits; s2++) {
            const size_t oi = ((size_t)bh * a.splits + s2) * BM + r;
            const float m = __ldcg(a.MP + oi);
            const float w = m > -INFINITY ? exp2f(m - mx) : 0.f;
            o += w * __ldcg(a.OP + oi * D + c);
            den += w * __ldcg(a.LP + oi);
          }
          const size_t od = (size_t)b * (a.HKV * G * D) + (size_t)(h * G + r) * D + c;
          if (a.out_f32) reinterpret_cast<float*>(a.out)[od] = o / den;
          else reinterpret_cast<__nv_bfloat16*>(a.out)[od] = __float2bfloat16(o / den);
        }
        if (threadIdx.x == 0) a.cnt[bh] = 0;
      }
    }
  }  // work items
}

template <class C>
void launch(const Args& a, cudaStream_t st) {
  constexpr int SB0 = VL<C>::BYTES, SBMAX = SB0 + (C::E0 == 2 ? 16 * 1028 : 0);
  const int SB = SB0 + (C::E0 == 2 ? 16 * (a.chunk / 128 + 2) : 0);
  auto k = vq4<C>;
  static int slots = -1;
  if (slots < 0) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SBMAX);
    int dev = 0, sms = 0, nb = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, C::NW * 32, SB);
    slots = sms * (nb > 0 ? nb : 1);
  }
  if constexpr (C::PS) {
    const int W = a.BH * a.splits;
    int sl = slots;
    if constexpr (C::E0 == 2) {  // smem depends on the chunk: resident blocks per SM at this size
      int dev = 0, sms = 0, nb = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, C::NW * 32, SB);
      sl = sms * (nb > 0 ? nb : 1);
    }
    k<<<W < sl ? W : sl, C::NW * 32, SB, st>>>(a);
  } else {
    k<<<dim3(a.BH, a.splits), C::NW * 32, SB, st>>>(a);
  }
}
template <class C>
int attr(int* regs, int* smem_b, int* local_b) {
  cudaFuncAttributes fa;
  cudaError_t e = cudaFuncGetAttributes(&fa, vq4<C>);
  *regs = fa.numRegs;
  *local_b = (int)fa.localSizeBytes;
  *smem_b = VL<C>::BYTES;
  return (int)e;
}

}  // namespace vg4
