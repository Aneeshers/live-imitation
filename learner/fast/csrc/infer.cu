// Robot inference of the diffusion policy (policy.candidates, 8 candidates) for one observation on sm_86, as ONE
// persistent cooperative kernel:
//   uint8 (128,128,9) -> networks.Encoder (stem + 32 fused 3x3 convs + head) -> latent
//   -> 10 DDIM (eta = 1) steps of networks.Denoiser over 8 candidates -> window at the delay -> policy.limit -> (8, E*14)
//
// All phases run in one kernel separated by a software grid barrier. Tensor-core math is mma.sync.m16n8k16 (fp16 x fp16
// -> fp32) through CuTe's SM80 atom; B operands come from shared memory through CuTe's ldmatrix atom; weights are
// pre-swizzled into A-fragment order (512 B per 16x16 tile, fast/infer.py) so a warp streams them with one 16-byte
// cp.async / ld.global.nc per lane, with explicit L2 eviction-priority hints. GroupNorm statistics come from the conv
// epilogues (atomics) and GroupNorm-apply + ReLU are fused into the next conv's input staging; the 1x1 projection
// shortcut is fused into Conv_1 as extra K; the time-embedding branch and its Dense rows are precomputed per weight
// version (Ct table).
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cute/arch/mma_sm80.hpp>
#include <cute/arch/copy_sm75.hpp>
#include "infer_tune.h"

#define NTHR 256
#define NWARP 8
// Chunk shape, fixed at compile time (build.sh -DFB_H=chunk -DFB_E=execute): FB_CH = noisy-chunk width, FB_CHP = FB_CH
// padded to 16 (MMA K/M tiles), FB_KX = its 16-wide tiles, FB_ED = executed width.
#define FB_D 14
#define FB_CH (FB_H * FB_D)
#define FB_CHP ((FB_CH + 15) / 16 * 16)
#define FB_KX (FB_CHP / 16)
#define FB_ED (FB_E * FB_D)
static_assert(FB_KX <= 9, "denoiser x tiles: at most 8 warps + 1");
static_assert(FB_E >= 1 && FB_E <= FB_H, "execute");

// ------------------------------------------------------------------------------------------------ primitives
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t a0, const uint32_t a1, const uint32_t a2,
                                         const uint32_t a3, uint32_t b0, uint32_t b1) {
  cute::SM80_16x8x16_F32F16F16F32_TN::fma(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0, b1, d[0], d[1], d[2], d[3]);
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint4 a, uint32_t b0, uint32_t b1) {
  mma16816(d, a.x, a.y, a.z, a.w, b0, b1);
}
__device__ __forceinline__ void ldsm2(const void* p, uint32_t& r0, uint32_t& r1) {
  cute::SM75_U32x2_LDSM_N::copy(*reinterpret_cast<const cute::uint128_t*>(p), r0, r1);
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t policy_evict_last() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
// cp.async 16 B, L2-only (.cg), with an L2 eviction-priority policy
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, uint64_t pol) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "l"(pol));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
// streaming read-only weight load: no L1 allocation, L2 policy hint
__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ uint4 lds128(const void* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float swishf(float x) { return x / (1.f + __expf(-x)); }

// Software grid barrier on a monotonically increasing 64-bit counter (no reset needed across launches).
struct GridBar {
  unsigned long long* ctr; unsigned long long target;
  __device__ void init(unsigned long long* c) {
    ctr = c;
    if (threadIdx.x == 0) {
      unsigned long long v;
      asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(c) : "memory");
      target = (v / gridDim.x) * gridDim.x;   // at most gridDim.x-1 arrivals of this launch can precede this read
    }
  }
  __device__ __forceinline__ void sync() {
    __syncthreads();
    if (threadIdx.x == 0) {
      target += gridDim.x;
      asm volatile("red.release.gpu.global.add.u64 [%0], 1;" ::"l"(ctr) : "memory");
      unsigned long long v;
      do { asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ctr) : "memory"); } while (v < target);
    }
    __syncthreads();
  }
};

// ------------------------------------------------------------------------------------------------ parameters
struct Net {
  // I/O (device pointers); state = [normalized qpos (14), anchor (14), delay]
  const uint8_t* img; const float* state; const float* xT; const float* zs; float* out;
  // weights
  const uint4* stem_w; const uint4* conv_w[32]; const uint4* proj_w[3];
  const float* gn_g[33]; const float* gn_b[33];
  const __half* head_w; const float* head_b; const float* head_lng; const float* head_lnb;
  const uint4* Wa; const uint4* Ws; const uint4* W1[3]; const uint4* W2[3]; const uint4* W3;
  const float* b1[3]; const float* b2[3]; const float* b3; const float* lng[3]; const float* lnb[3];
  const float* Ct; const float* consts;
  // workspace
  float* T[17]; float* Y[16]; float* stats; float* head_acc; float* h; __half* v; float* x; float* hs;
  unsigned long long* bar;
};
// stats layout: [gn index 0..32][group 0..3][sum, sumsq]
#define STAT(n, gi) ((n).stats + (gi) * 8)

template <int TH_, int TW_, int COT_, int KS_, int WM_, int WN_, int WK_>
struct Cfg { static constexpr int TH = TH_, TW = TW_, COT = COT_, KS = KS_, WM = WM_, WN = WN_, WK = WK_; };
using C0 = Cfg<CFG_K0>; using C1 = Cfg<CFG_K1>; using C2 = Cfg<CFG_K2>; using C3 = Cfg<CFG_K3>; using C4 = Cfg<CFG_K4>;
using C5 = Cfg<CFG_K5>; using C6 = Cfg<CFG_K6>; using C7 = Cfg<CFG_K7>; using C8 = Cfg<CFG_K8>; using C9 = Cfg<CFG_K9>;

// Group sums (sum, sumsq) of a whole NHWC fp32 tensor with C channels / 4 groups, into smem out[8].
template <int NEL, int C>
__device__ void tensor_stats(const float* x, float* out) {
  static_assert(1024 % C == 0, "fixed group per thread");
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 8) out[tid] = 0.f;
  float s = 0.f, ss = 0.f;
#pragma unroll 8
  for (int i = tid; i < NEL / 4; i += NTHR) {
    const float4 v = __ldcg(reinterpret_cast<const float4*>(x) + i);
    s += (v.x + v.y) + (v.z + v.w); ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
  }
  constexpr int GT = (C / 16) < 32 ? (C / 16) : 32;   // lanes sharing a group, contiguous
#pragma unroll
  for (int o = GT / 2; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); ss += __shfl_xor_sync(0xffffffffu, ss, o); }
  __syncthreads();
  if (lane % GT == 0) { const int grp = ((tid * 4) % C) / (C / 4); atomicAdd(out + grp * 2, s); atomicAdd(out + grp * 2 + 1, ss); }
  __syncthreads();
}

// ------------------------------------------------------------------------------------------------ 3x3 conv phase
// out[HOxHOxCOUT] = conv3x3_S( relu(GN(in)) ) [+ in_resid (identity) | + conv1x1_2(raw proj_in)], fp32 NHWC,
// and GN statistics of out into out_st. Implicit GEMM: M = cout (weights, A), N = pixels (B, from smem), K = 9*Cin.
template <int CIN, int COUT, int HO, int S, int PCIN, bool RES, class C, bool CST>
struct Conv {   // CST: input statistics computed here from the whole input tensor (producer was split-K)
  static constexpr int HI = HO * S, PAD = (S == 1) ? 1 : 0;
  static constexpr int KS = C::KS, CC = CIN / KS, CT = CC / 16;
  static constexpr int PKS = (PCIN > 0 && PCIN % (16 * KS) == 0) ? KS : 1;
  static constexpr int PCC = PCIN > 0 ? PCIN / PKS : 0, PCT = PCC / 16;
  static constexpr int THI = (C::TH - 1) * S + 3, TWI = (C::TW - 1) * S + 3;
  static constexpr int NPIX = C::TH * C::TW, NT = NPIX / 8, MT = C::COT / 16;
  static constexpr int KTM = 9 * CT, KTT = KTM + PCT;
  static constexpr int NTX = HO / C::TW, NPT = (HO / C::TH) * NTX, NCT = COUT / C::COT, NITEM = NPT * NCT * KS;
  static constexpr int ISTR = CC + 8, PSTR = PCC + 8;
  static constexpr int MTW = MT / C::WM, NTW = NT / C::WN;
  static constexpr int SM_W = MT * KTT * 512;
  static constexpr int SM_IN = THI * TWI * ISTR * 2;
  static constexpr int SM_P = PCIN ? NPIX * PSTR * 2 : 0;
  static constexpr int SM_RED = (C::WK > 1) ? (C::WK - 1) * C::WM * C::WN * 32 * MTW * NTW * 4 * 4 : 0;
  static constexpr int O_IN = SM_W, O_P = O_IN + SM_IN, O_RED = O_P + SM_P, O_SCB = O_RED + SM_RED;
  static constexpr int O_FLAG = O_SCB + CC * 8, O_CST = O_FLAG + 16, SMEM = O_CST + 32;
  static_assert(C::WM * C::WN * C::WK == NWARP, "warp grid");
  static_assert(MT % C::WM == 0 && NT % C::WN == 0 && HO % C::TH == 0 && HO % C::TW == 0, "tiles");
  static_assert((COUT / 4) % C::COT == 0 && CC % 16 == 0, "groups");
  static_assert(SMEM <= 99 * 1024, "smem");

  // L2 prefetch of the weights of this CTA's first item (issued before the barrier that precedes the phase)
  static __device__ void prefetch(const uint4* W, const uint4* PW) {
    for (int item = blockIdx.x; item < NITEM; item += gridDim.x) {
    const int s = item % KS, ct = (item / KS) % NCT;
    const char* base = reinterpret_cast<const char*>(W + (size_t)((ct * KS + s) * MT) * KTM * 32);
    for (int i = threadIdx.x * 128; i < MT * KTM * 512; i += NTHR * 128) prefetch_l2(base + i);
    if (PCIN && (PKS == KS || s == 0)) {
      const int sp = (PKS == KS) ? s : 0;
      const char* pb = reinterpret_cast<const char*>(PW + (size_t)((ct * PKS + sp) * MT) * PCT * 32);
      for (int i = threadIdx.x * 128; i < MT * PCT * 512; i += NTHR * 128) prefetch_l2(pb + i);
    }
    }
  }

  static __device__ void issue(int item, const uint4* W, const uint4* PW, char* smem) {
    if (item >= NITEM) return;
    const int tid = threadIdx.x;
    const uint64_t pol = policy_evict_first();
    uint4* w_s = reinterpret_cast<uint4*>(smem);
    const int s = item % KS, ct = (item / KS) % NCT;
    const bool hasP = PCIN > 0 && (PKS == KS || s == 0);
    const int sp = (PKS == KS) ? s : 0;
    const uint4* src = W + (size_t)((ct * KS + s) * MT) * KTM * 32;
    for (int i = tid; i < MT * KTM * 32; i += NTHR) {
      const int mt = i / (KTM * 32), r = i % (KTM * 32);
      cp_async16(w_s + mt * KTT * 32 + r, src + i, pol);
    }
    if (hasP) {
      const uint4* ps = PW + (size_t)((ct * PKS + sp) * MT) * PCT * 32;
      for (int i = tid; i < MT * PCT * 32; i += NTHR) {
        const int mt = i / (PCT * 32), r = i % (PCT * 32);
        cp_async16(w_s + mt * KTT * 32 + KTM * 32 + r, ps + i, pol);
      }
    }
    cp_async_commit();
  }
  static __device__ void run(const float* in, const float* in_st, const float* gam, const float* bet,
                             const uint4* W, const uint4* PW, const float* rin, float* out, float* out_st,
                             char* smem) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int wm = warp % C::WM, wn = (warp / C::WM) % C::WN, wk = warp / (C::WM * C::WN);
    const uint64_t pol = policy_evict_first();
    uint4* w_s = reinterpret_cast<uint4*>(smem);
    __half* in_s = reinterpret_cast<__half*>(smem + O_IN);
    __half* p_s = reinterpret_cast<__half*>(smem + O_P);
    float* red = reinterpret_cast<float*>(smem + O_RED);
    float2* scb = reinterpret_cast<float2*>(smem + O_SCB);
    const float inv_cnt = 1.f / float(HI * HI * (CIN / 4));
    float* cst = reinterpret_cast<float*>(smem + O_CST);
    if constexpr (CST) tensor_stats<HI * HI * CIN, CIN>(in, cst);

    for (int item = blockIdx.x; item < NITEM; item += gridDim.x) {
      const int s = item % KS, ct = (item / KS) % NCT, pt = item / (KS * NCT);
      const int oy0 = (pt / NTX) * C::TH, ox0 = (pt % NTX) * C::TW;
      const bool hasP = PCIN > 0 && (PKS == KS || s == 0);
      const int sp = (PKS == KS) ? s : 0;
      const int ktt = KTM + (hasP ? PCT : 0);
      // 1) weights -> smem (async), layout [mt][KTT]; the first item's copy was issued before the barrier
      if (item != blockIdx.x) issue(item, W, PW, smem);
      // 2) raw input halo loads issued first (registers), overlapping the GN-statistics round trip
      constexpr int NLD = (THI * TWI * (CC / 4) + NTHR - 1) / NTHR;
      float4 raw[NLD];
#pragma unroll
      for (int q = 0; q < NLD; q++) {
        const int i = tid + q * NTHR;
        raw[q] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < THI * TWI * (CC / 4)) {
          const int c4 = i % (CC / 4), pix = i / (CC / 4);
          const int iy = oy0 * S - PAD + pix / TWI, ix = ox0 * S - PAD + pix % TWI;
          if (iy >= 0 && iy < HI && ix >= 0 && ix < HI)
            raw[q] = __ldcg(reinterpret_cast<const float4*>(in + (size_t)(iy * HI + ix) * CIN + s * CC + c4 * 4));
        }
      }
      for (int c = tid; c < CC; c += NTHR) {
        const int ch = s * CC + c, grp = ch / (CIN / 4);
        const float s0 = CST ? cst[grp * 2] : __ldcg(in_st + grp * 2), s1 = CST ? cst[grp * 2 + 1] : __ldcg(in_st + grp * 2 + 1);
        const float mean = s0 * inv_cnt;
        const float var = fmaxf(s1 * inv_cnt - mean * mean, 0.f);
        const float sc = rsqrtf(var + 1e-6f) * gam[ch];
        scb[c] = make_float2(sc, bet[ch] - mean * sc);
      }
      __syncthreads();
      // 3) input halo -> relu(GN(x)) fp16 smem [pix][ISTR]
#pragma unroll
      for (int q = 0; q < NLD; q++) {
        const int i = tid + q * NTHR;
        const int c4 = i % (CC / 4), pix = i / (CC / 4);
        const int iy = oy0 * S - PAD + pix / TWI, ix = ox0 * S - PAD + pix % TWI;
        uint2 hv = make_uint2(0u, 0u);
        if (i < THI * TWI * (CC / 4) && iy >= 0 && iy < HI && ix >= 0 && ix < HI) {
          const float4 v = raw[q];
          const float2 a = scb[c4 * 4], b = scb[c4 * 4 + 1], c = scb[c4 * 4 + 2], d = scb[c4 * 4 + 3];
          hv.x = pack_half2(fmaxf(fmaf(v.x, a.x, a.y), 0.f), fmaxf(fmaf(v.y, b.x, b.y), 0.f));
          hv.y = pack_half2(fmaxf(fmaf(v.z, c.x, c.y), 0.f), fmaxf(fmaf(v.w, d.x, d.y), 0.f));
        }
        if (i < THI * TWI * (CC / 4)) *reinterpret_cast<uint2*>(in_s + pix * ISTR + c4 * 4) = hv;
      }
      // 4) projection input (raw block input at stride-2 positions)
      if (hasP) {
        for (int i = tid; i < NPIX * (PCC / 4); i += NTHR) {
          const int c4 = i % (PCC / 4), p = i / (PCC / 4);
          const int oy = oy0 + p / C::TW, ox = ox0 + p % C::TW;
          const float4 v = __ldcg(reinterpret_cast<const float4*>(rin + (size_t)((2 * oy) * (2 * HO) + 2 * ox) * PCIN + sp * PCC + c4 * 4));
          *reinterpret_cast<uint2*>(p_s + p * PSTR + c4 * 4) = make_uint2(pack_half2(v.x, v.y), pack_half2(v.z, v.w));
        }
      }
      cp_async_wait_all();
      __syncthreads();
      // 5) tensor-core main loop
      float acc[MTW][NTW][4];
#pragma unroll
      for (int i = 0; i < MTW; i++)
#pragma unroll
        for (int j = 0; j < NTW; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
      int poff[NTW], ppoff[NTW];
      const int kh = ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int j = 0; j < NTW; j++) {
        const int p = (wn * NTW + j) * 8 + (lane & 7), py = p / C::TW, px = p % C::TW;
        poff[j] = ((py * S) * TWI + px * S) * ISTR + kh;
        ppoff[j] = p * PSTR + kh;
      }
      for (int kt = wk; kt < ktt; kt += C::WK) {
        uint4 a[MTW];
#pragma unroll
        for (int i = 0; i < MTW; i++) a[i] = lds128(w_s + ((wm * MTW + i) * KTT + kt) * 32 + lane);
        if (kt < KTM) {
          const int rs = kt / CT, c = kt % CT, r = rs / 3, sx = rs % 3;
          const int off = (r * TWI + sx) * ISTR + c * 16;
#pragma unroll
          for (int j = 0; j < NTW; j++) {
            uint32_t b0, b1; ldsm2(in_s + poff[j] + off, b0, b1);
#pragma unroll
            for (int i = 0; i < MTW; i++) mma16816(acc[i][j], a[i], b0, b1);
          }
        } else {
          const int off = (kt - KTM) * 16;
#pragma unroll
          for (int j = 0; j < NTW; j++) {
            uint32_t b0, b1; ldsm2(p_s + ppoff[j] + off, b0, b1);
#pragma unroll
            for (int i = 0; i < MTW; i++) mma16816(acc[i][j], a[i], b0, b1);
          }
        }
      }
      // 6) reduce across k-warps
      if constexpr (C::WK > 1) {
        const int slot = (wm + C::WM * wn) * 32 + lane;
        if (wk > 0) {
          float* r = red + ((size_t)(wk - 1) * C::WM * C::WN * 32 + slot) * (MTW * NTW * 4);
#pragma unroll
          for (int i = 0; i < MTW; i++)
#pragma unroll
            for (int j = 0; j < NTW; j++)
#pragma unroll
              for (int e = 0; e < 4; e++) r[(i * NTW + j) * 4 + e] = acc[i][j][e];
        }
        __syncthreads();
        if (wk == 0) {
          for (int q = 1; q < C::WK; q++) {
            const float* r = red + ((size_t)(q - 1) * C::WM * C::WN * 32 + slot) * (MTW * NTW * 4);
#pragma unroll
            for (int i = 0; i < MTW; i++)
#pragma unroll
              for (int j = 0; j < NTW; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[i][j][e] += r[(i * NTW + j) * 4 + e];
          }
        }
      }
      // 7) epilogue
      if (wk == 0) {
#pragma unroll
        for (int i = 0; i < MTW; i++) {
          const int cob = ct * C::COT + (wm * MTW + i) * 16, co0 = cob + g, co1 = co0 + 8;
          float sm = 0.f, sq = 0.f;
#pragma unroll
          for (int j = 0; j < NTW; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
              const int p = (wn * NTW + j) * 8 + 2 * t4 + e;
              const int pix = (oy0 + p / C::TW) * HO + ox0 + p % C::TW;
              float v0 = acc[i][j][e], v1 = acc[i][j][2 + e];
              if (RES && (KS == 1 || s == 0)) {
                v0 += __ldcg(rin + (size_t)pix * COUT + co0); v1 += __ldcg(rin + (size_t)pix * COUT + co1);
              }
              if constexpr (KS == 1) {
                out[(size_t)pix * COUT + co0] = v0; out[(size_t)pix * COUT + co1] = v1;
                sm += v0 + v1; sq += v0 * v0 + v1 * v1;
              } else {
                atomicAdd(out + (size_t)pix * COUT + co0, v0); atomicAdd(out + (size_t)pix * COUT + co1, v1);
              }
            }
          if constexpr (KS == 1) {
            sm = warp_sum(sm); sq = warp_sum(sq);
            if (lane == 0) { const int grp = cob / (COUT / 4); atomicAdd(out_st + grp * 2, sm); atomicAdd(out_st + grp * 2 + 1, sq); }
          }
        }
      }
      __syncthreads();
    }
  }
  static __device__ void zero_out(float* out) {   // split-K outputs must be zero before the next launch
    if constexpr (KS > 1) {
      for (int i = blockIdx.x * NTHR + threadIdx.x; i < HO * HO * COUT / 4; i += gridDim.x * NTHR)
        reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
};

// ------------------------------------------------------------------------------------------------ stem
// normalize(u8) -> conv7x7/2 (pad 2,3) 9->64 -> maxpool 3x3/2 (pad 0,1, -inf) -> T0 (32x32x64) + GN stats.
// K is laid out per kernel row: k = r*64 + (s*9 + cin), so B is 63 contiguous input values per row.
template <int PH, int PW>
struct Stem {
  static constexpr int IC = 9;
  static constexpr int RKT = (7 * IC + 15) / 16, KT = 7 * RKT;
  static constexpr int CH = 2 * PH + 1, CW = 2 * PW + 1, NCONV = CH * CW, NTS = (NCONV + 7) / 8, NTW = (NTS + 1) / 2;
  static constexpr int RIN = 4 * PH + 7, CINW = (4 * PW + 7) * IC, RSTR = CINW + 9;
  static constexpr int NITEM = (32 / PH) * (32 / PW);
  static constexpr int O_IN = 4 * KT * 512, O_CONV = O_IN + ((RIN * RSTR * 2 + 15) / 16) * 16;
  static constexpr int SMEM = O_CONV + 64 * NCONV * 4;
  static_assert(SMEM <= 99 * 1024, "stem smem");
  static __device__ void run(const Net& n, char* smem) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    uint4* w_s = reinterpret_cast<uint4*>(smem);
    __half* in_s = reinterpret_cast<__half*>(smem + O_IN);
    float* conv_s = reinterpret_cast<float*>(smem + O_CONV);
    const uint64_t pol = policy_evict_last();
    bool wloaded = false;
    float* out = n.T[0]; float* st = STAT(n, 0);
    for (int item = blockIdx.x; item < NITEM; item += gridDim.x) {
      if (!wloaded) { for (int i = tid; i < 4 * KT * 32; i += NTHR) cp_async16(w_s + i, n.stem_w + i, pol); cp_async_commit(); wloaded = true; }
      const int py0 = (item / (32 / PW)) * PH, px0 = (item % (32 / PW)) * PW;
      const int iy0 = 4 * py0 - 2, ix0 = 4 * px0 - 2;
      for (int i = tid; i < RIN * RSTR; i += NTHR) {
        const int row = i / RSTR, col = i % RSTR;
        const int iy = iy0 + row, ix = ix0 + col / IC;
        float v = 0.f;
        if (col < CINW && iy >= 0 && iy < 128 && ix >= 0 && ix < 128) {
          const int c3 = (col % IC) % 3;
          const float mu = c3 == 0 ? .485f : (c3 == 1 ? .456f : .406f);
          const float sd = c3 == 0 ? .229f : (c3 == 1 ? .224f : .225f);
          v = (float(n.img[(iy * 128 + ix) * IC + col % IC]) / 255.f - mu) / sd;
        }
        in_s[i] = __float2half_rn(v);
      }
      cp_async_wait_all();
      __syncthreads();
      const int wm = warp & 3, wn = warp >> 2;
      float acc[NTW][4];
      int boff[NTW];
#pragma unroll
      for (int j = 0; j < NTW; j++) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        int p = (wn + 2 * j) * 8 + g; if (p >= NCONV) p = 0;
        boff[j] = (2 * (p / CW)) * RSTR + 2 * (p % CW) * IC + 2 * t4;
      }
#pragma unroll 4
      for (int kt = 0; kt < KT; kt++) {
        const uint4 a = lds128(w_s + (wm * KT + kt) * 32 + lane);
        const int off = (kt / RKT) * RSTR + (kt % RKT) * 16;
#pragma unroll
        for (int j = 0; j < NTW; j++) {
          if (wn + 2 * j < NTS) {
            const __half* bp = in_s + boff[j] + off;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bp), b1 = *reinterpret_cast<const uint32_t*>(bp + 8);
            mma16816(acc[j], a, b0, b1);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < NTW; j++) {
        if (wn + 2 * j >= NTS) continue;
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int p = (wn + 2 * j) * 8 + 2 * t4 + e;
          if (p < NCONV) { conv_s[(wm * 16 + g) * NCONV + p] = acc[j][e]; conv_s[(wm * 16 + g + 8) * NCONV + p] = acc[j][2 + e]; }
        }
      }
      __syncthreads();
      float sm = 0.f, sq = 0.f;
      for (int i = tid; i < PH * PW * 64; i += NTHR) {
        const int co = i % 64, pp = i / 64, py = pp / PW, px = pp % PW;
        float m = -INFINITY;
#pragma unroll
        for (int a = 0; a < 3; a++)
#pragma unroll
          for (int b = 0; b < 3; b++) {
            const int gy = 2 * (py0 + py) + a, gx = 2 * (px0 + px) + b;
            if (gy < 64 && gx < 64) m = fmaxf(m, conv_s[co * NCONV + (2 * py + a) * CW + 2 * px + b]);
          }
        out[((py0 + py) * 32 + px0 + px) * 64 + co] = m;
        sm += m; sq += m * m;
      }
      // thread's channel is fixed (stride 256 % 64 == 0): lanes 0-15 / 16-31 share a group
#pragma unroll
      for (int o = 8; o; o >>= 1) { sm += __shfl_xor_sync(0xffffffffu, sm, o); sq += __shfl_xor_sync(0xffffffffu, sq, o); }
      if ((lane & 15) == 0) { const int grp = (tid % 64) / 16; atomicAdd(st + grp * 2, sm); atomicAdd(st + grp * 2 + 1, sq); }
      __syncthreads();
    }
  }
};

// ------------------------------------------------------------------------------------------------ head
// relu(GN(T16)) flatten (h,w,c) -> Dense 8192x512 (split-K over items, fp32 atomics into head_acc)
template <int KCH, bool CST>
struct Head {
  static constexpr int NITEM = 8192 / KCH;
  static __device__ void prefetch(const Net& n) {
    for (int item = blockIdx.x; item < NITEM; item += gridDim.x) {
      const char* b = reinterpret_cast<const char*>(n.head_w + (size_t)item * KCH * 512);
      for (int i = threadIdx.x * 128; i < KCH * 1024; i += NTHR * 128) prefetch_l2(b + i);
    }
  }
  static __device__ void run(const Net& n, char* smem) {
    float* a_s = reinterpret_cast<float*>(smem);
    float* part = a_s + KCH;   // [4][512]
    const int tid = threadIdx.x;
    const float* st = STAT(n, 32);
    const uint64_t pol = policy_evict_first();
    float* cst = part + 2048;
    if (CST) tensor_stats<8192, 512>(n.T[16], cst);
    for (int item = blockIdx.x; item < NITEM; item += gridDim.x) {
      const int k0 = item * KCH;
      for (int k = tid; k < KCH; k += NTHR) {
        const int c = (k0 + k) % 512, grp = c / 128;
        const float s0 = CST ? cst[grp * 2] : __ldcg(st + grp * 2), s1 = CST ? cst[grp * 2 + 1] : __ldcg(st + grp * 2 + 1);
        const float mean = s0 * (1.f / 2048.f);
        const float var = fmaxf(s1 * (1.f / 2048.f) - mean * mean, 0.f);
        const float v = (__ldcg(n.T[16] + k0 + k) - mean) * rsqrtf(var + 1e-6f) * n.gn_g[32][c] + n.gn_b[32][c];
        a_s[k] = fmaxf(v, 0.f);
      }
      __syncthreads();
      const int o8 = (tid & 63) * 8, kq = tid >> 6;   // 64 threads cover 512 outputs, 4 k-quarters
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 8
      for (int k = kq; k < KCH; k += 4) {
        const uint4 w = ldg_w(reinterpret_cast<const uint4*>(n.head_w + (size_t)(k0 + k) * 512 + o8), pol);
        const __half2* h2 = reinterpret_cast<const __half2*>(&w);
        const float a = a_s[k];
#pragma unroll
        for (int q = 0; q < 4; q++) { const float2 f = __half22float2(h2[q]); acc[2 * q] += a * f.x; acc[2 * q + 1] += a * f.y; }
      }
#pragma unroll
      for (int q = 0; q < 8; q++) part[kq * 512 + o8 + q] = acc[q];
      __syncthreads();
      for (int o = tid; o < 512; o += NTHR)
        atomicAdd(n.head_acc + o, part[o] + part[512 + o] + part[1024 + o] + part[1536 + o]);
      __syncthreads();
    }
  }
};

// ------------------------------------------------------------------------------------------------ denoiser
// h: [8][512] fp32 residual stream, v: [8][2048] fp16, x: [8][140] fp32. Activations are the mma B operand
// (n = candidate), weights the A operand (m = output feature): N = 8 exactly fills an m16n8k16 tile.
#define XSTR (FB_CHP + 8)      // halves per row for x (FB_CHP + 8; 152 at H10)
#define USTR 520      // 512 + 8
#define SSTR 552      // 544 + 8
#define VSTR 1032     // 1024 + 8
struct Den {
  // shared-memory carve-up (bytes)
  static constexpr int O_U = 0;                        // u / swish(h) fp16 [8][USTR]
  static constexpr int O_V = O_U + 8 * USTR * 2;       // v slice fp16 [8][VSTR]
  static constexpr int O_X = O_V + 8 * VSTR * 2;       // x hi/lo fp16 [2][8][XSTR]
  static constexpr int O_S = O_X + 2 * 8 * XSTR * 2;   // s fp16 [8][SSTR]
  static constexpr int O_RED = O_S + 8 * SSTR * 2;     // [8 warps][2][32][4] fp32
  static constexpr int O_LAT = O_RED + 8 * 2 * 32 * 4 * 4;  // latent fp32 [512] + scratch
  static constexpr int SMEM = O_LAT + 512 * 4 + 64 * 4;

  // per-warp register-prefetched weight fragments for the next phase
  struct Frag { uint4 r[8]; };

  static __device__ __forceinline__ int u_mtiles() { return blockIdx.x + gridDim.x < 128 ? 2 : (blockIdx.x < 128 ? 1 : 0); }

  static __device__ void load_A(Frag& f, const Net& n, uint64_t pol) {
    const int c = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (c >= 32) return;
    if (w < FB_KX) f.r[0] = ldg_w(n.Wa + (c * FB_KX + w) * 32 + lane, pol);
    if (FB_KX > 8 && w == 0) f.r[1] = ldg_w(n.Wa + (c * FB_KX + 8) * 32 + lane, pol);
  }
  static __device__ void load_U(Frag& f, const Net& n, int b, uint64_t pol) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nm = u_mtiles();
    for (int j = 0; j < 2; j++) if (j < nm) {
      const int mt = blockIdx.x + j * gridDim.x;
#pragma unroll
      for (int q = 0; q < 4; q++) f.r[j * 4 + q] = ldg_w(n.W1[b] + (mt * 32 + w * 4 + q) * 32 + lane, pol);
    }
  }
  static __device__ void load_D(Frag& f, const Net& n, int b, uint64_t pol) {
    const int c = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (c >= 64) return;
    const int mt = c & 31, kh = c >> 5;
#pragma unroll
    for (int q = 0; q < 8; q++) f.r[q] = ldg_w(n.W2[b] + (mt * 128 + kh * 64 + w * 8 + q) * 32 + lane, pol);
  }
  static __device__ void load_O(Frag& f, const Net& n, uint64_t pol) {
    const int c = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (c >= FB_KX) return;
#pragma unroll
    for (int q = 0; q < 4; q++) f.r[q] = ldg_w(n.W3 + (c * 32 + w * 4 + q) * 32 + lane, pol);
  }

  // cross-warp reduction of one 16x8 C tile per warp (slot j); result valid in warp `dst`
  static __device__ __forceinline__ void reduce8(float (&acc)[4], float* red, int j, int dst) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float4* r = reinterpret_cast<float4*>(red);
    r[(w * 2 + j) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    if (w == dst) {
      float4 s = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int q = 0; q < 8; q++) { const float4 v = r[(q * 2 + j) * 32 + lane]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
      acc[0] = s.x; acc[1] = s.y; acc[2] = s.z; acc[3] = s.w;
    }
  }

  // LayerNorm (or swish) of h rows into fp16 smem [8][USTR]; warp w handles candidate row w
  template <bool LN>
  static __device__ void stage_h(const Net& n, int b, __half* u) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[16];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float4 f = __ldcg(reinterpret_cast<const float4*>(n.h + w * 512 + q * 128 + lane * 4));
      v[q * 4] = f.x; v[q * 4 + 1] = f.y; v[q * 4 + 2] = f.z; v[q * 4 + 3] = f.w;
    }
    if (LN) {
      float s = 0.f;
#pragma unroll
      for (int q = 0; q < 16; q++) s += v[q];
      const float mean = warp_sum(s) * (1.f / 512.f);
      float d = 0.f;
#pragma unroll
      for (int q = 0; q < 16; q++) d += (v[q] - mean) * (v[q] - mean);
      const float rstd = rsqrtf(warp_sum(d) * (1.f / 512.f) + 1e-6f);
#pragma unroll
      for (int q = 0; q < 16; q++) {
        const int k = (q >> 2) * 128 + lane * 4 + (q & 3);
        v[q] = (v[q] - mean) * rstd * n.lng[b][k] + n.lnb[b][k];
      }
    } else {
#pragma unroll
      for (int q = 0; q < 16; q++) v[q] = swishf(v[q]);
    }
#pragma unroll
    for (int q = 0; q < 4; q++)
      *reinterpret_cast<uint2*>(u + w * USTR + q * 128 + lane * 4) =
          make_uint2(pack_half2(v[q * 4], v[q * 4 + 1]), pack_half2(v[q * 4 + 2], v[q * 4 + 3]));
  }

  // h = x @ Wa^T + hs + Ct[t]   (first step: also hs = s @ Ws^T, s = [latent, qpos, 0])
  static __device__ void phaseA(const Net& n, Frag& f, int step, int t, char* smem, uint64_t pol) {
    const int c = blockIdx.x; if (c >= 32) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    __half* xs = reinterpret_cast<__half*>(smem + O_X);
    float* red = reinterpret_cast<float*>(smem + O_RED);
    const float* xsrc = step == 0 ? n.xT : n.x;
    for (int i = tid; i < 8 * FB_CHP; i += NTHR) {
      const int r = i / FB_CHP, k = i % FB_CHP;
      const float v = k < FB_CH ? __ldcg(xsrc + r * FB_CH + k) : 0.f;
      const __half hi = __float2half_rn(v);
      xs[r * XSTR + k] = hi;
      xs[8 * XSTR + r * XSTR + k] = __float2half_rn(v - __half2float(hi));
    }
    float hsv[4] = {0, 0, 0, 0};
    if (step == 0) {
      // latent = tanh(LN(head_acc + b)), then s = [latent, qpos (14), zeros (18)] replicated over 8 rows
      float* lat = reinterpret_cast<float*>(smem + O_LAT);
      float* scr = lat + 512;
      for (int k = tid; k < 512; k += NTHR) lat[k] = __ldcg(n.head_acc + k) + n.head_b[k];
      __syncthreads();
      float s = 0.f; for (int k = tid; k < 512; k += NTHR) s += lat[k];
      s = warp_sum(s); if (lane == 0) scr[w] = s; __syncthreads();
      float mean = 0.f; for (int q = 0; q < 8; q++) mean += scr[q]; mean *= (1.f / 512.f);
      float d = 0.f; for (int k = tid; k < 512; k += NTHR) d += (lat[k] - mean) * (lat[k] - mean);
      d = warp_sum(d); __syncthreads(); if (lane == 0) scr[w] = d; __syncthreads();
      float var = 0.f; for (int q = 0; q < 8; q++) var += scr[q]; var *= (1.f / 512.f);
      const float rstd = rsqrtf(var + 1e-6f);
      __half* ss = reinterpret_cast<__half*>(smem + O_S);
      for (int k = tid; k < 544; k += NTHR) {
        float v;
        if (k < 512) v = tanhf((lat[k] - mean) * rstd * n.head_lng[k] + n.head_lnb[k]);
        else v = (k < 526) ? n.state[k - 512] : 0.f;
        const __half hv = __float2half_rn(v);
        for (int r = 0; r < 8; r++) ss[r * SSTR + k] = hv;
      }
      __syncthreads();
      float acc[4] = {0, 0, 0, 0};
      for (int kt = w; kt < 34; kt += NWARP) {
        const uint4 a = ldg_w(n.Ws + (c * 34 + kt) * 32 + lane, pol);
        uint32_t b0, b1; ldsm2(ss + (lane & 7) * SSTR + kt * 16 + ((lane >> 3) & 1) * 8, b0, b1);
        mma16816(acc, a, b0, b1);
      }
      reduce8(acc, red, 1, 0);
      __syncthreads();
      hsv[0] = acc[0]; hsv[1] = acc[1]; hsv[2] = acc[2]; hsv[3] = acc[3];
      if (w == 0 && t4 == 0) { n.hs[c * 16 + g] = acc[0]; n.hs[c * 16 + g + 8] = acc[2]; }
    } else {
      __syncthreads();
    }
    float acc[4] = {0, 0, 0, 0};
    const int kh = ((lane >> 3) & 1) * 8;
    {
      uint32_t b0, b1;
      if (w < FB_KX) {
        ldsm2(xs + (lane & 7) * XSTR + w * 16 + kh, b0, b1); mma16816(acc, f.r[0], b0, b1);
        ldsm2(xs + 8 * XSTR + (lane & 7) * XSTR + w * 16 + kh, b0, b1); mma16816(acc, f.r[0], b0, b1);
      }
      if (FB_KX > 8 && w == 0) {
        ldsm2(xs + (lane & 7) * XSTR + 8 * 16 + kh, b0, b1); mma16816(acc, f.r[1], b0, b1);
        ldsm2(xs + 8 * XSTR + (lane & 7) * XSTR + 8 * 16 + kh, b0, b1); mma16816(acc, f.r[1], b0, b1);
      }
    }
    reduce8(acc, red, 0, 0);
    if (w == 0) {
      const int m0 = c * 16 + g, m1 = m0 + 8;
      const float h0 = step == 0 ? hsv[0] : __ldcg(n.hs + m0);
      const float h1 = step == 0 ? hsv[2] : __ldcg(n.hs + m1);
      const float c0 = n.Ct[t * 512 + m0], c1 = n.Ct[t * 512 + m1];
      // C fragment: (m0, n=2t4), (m0, 2t4+1), (m1, 2t4), (m1, 2t4+1)
      n.h[(2 * t4) * 512 + m0] = acc[0] + h0 + c0;
      n.h[(2 * t4 + 1) * 512 + m0] = acc[1] + h0 + c0;
      n.h[(2 * t4) * 512 + m1] = acc[2] + h1 + c1;
      n.h[(2 * t4 + 1) * 512 + m1] = acc[3] + h1 + c1;
    }
  }

  // v = swish(LN(h) @ W1^T + b1) for this CTA's m-tiles of 2048
  static __device__ void phaseU(const Net& n, Frag& f, int b, char* smem) {
    const int nm = u_mtiles(); if (!nm) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    __half* u = reinterpret_cast<__half*>(smem + O_U);
    float* red = reinterpret_cast<float*>(smem + O_RED);
    stage_h<true>(n, b, u);
    __syncthreads();
    const int kh = ((lane >> 3) & 1) * 8;
    float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
    for (int q = 0; q < 4; q++) {
      uint32_t b0, b1; ldsm2(u + (lane & 7) * USTR + (w * 4 + q) * 16 + kh, b0, b1);
      mma16816(acc[0], f.r[q], b0, b1);
      if (nm > 1) mma16816(acc[1], f.r[4 + q], b0, b1);
    }
    reduce8(acc[0], red, 0, 0);
    if (nm > 1) reduce8(acc[1], red, 1, 1); else __syncthreads();
    if (w < nm) {
      const int mt = blockIdx.x + w * gridDim.x, m0 = mt * 16 + g, m1 = m0 + 8;
      const float bb0 = n.b1[b][m0], bb1 = n.b1[b][m1];
      const float a0 = w ? acc[1][0] : acc[0][0], a1 = w ? acc[1][1] : acc[0][1];
      const float a2 = w ? acc[1][2] : acc[0][2], a3 = w ? acc[1][3] : acc[0][3];
      n.v[(2 * t4) * 2048 + m0] = __float2half_rn(swishf(a0 + bb0));
      n.v[(2 * t4 + 1) * 2048 + m0] = __float2half_rn(swishf(a1 + bb0));
      n.v[(2 * t4) * 2048 + m1] = __float2half_rn(swishf(a2 + bb1));
      n.v[(2 * t4 + 1) * 2048 + m1] = __float2half_rn(swishf(a3 + bb1));
    }
  }

  // h += v @ W2^T + b2 ; CTA c<64: m-tile c%32, K half c/32 (fp32 atomics)
  static __device__ void phaseD(const Net& n, Frag& f, int b, char* smem) {
    const int c = blockIdx.x; if (c >= 64) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int mt = c & 31, khalf = c >> 5;
    __half* vs = reinterpret_cast<__half*>(smem + O_V);
    float* red = reinterpret_cast<float*>(smem + O_RED);
    for (int i = tid; i < 8 * 128; i += NTHR) {
      const int r = i / 128, q = i % 128;
      *reinterpret_cast<uint4*>(vs + r * VSTR + q * 8) = __ldcg(reinterpret_cast<const uint4*>(n.v + r * 2048 + khalf * 1024 + q * 8));
    }
    __syncthreads();
    const int kh = ((lane >> 3) & 1) * 8;
    float acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int q = 0; q < 8; q++) {
      uint32_t b0, b1; ldsm2(vs + (lane & 7) * VSTR + (w * 8 + q) * 16 + kh, b0, b1);
      mma16816(acc, f.r[q], b0, b1);
    }
    reduce8(acc, red, 0, 0);
    if (w == 0) {
      const int m0 = mt * 16 + g, m1 = m0 + 8;
      const float bb0 = khalf == 0 ? n.b2[b][m0] : 0.f, bb1 = khalf == 0 ? n.b2[b][m1] : 0.f;
      atomicAdd(n.h + (2 * t4) * 512 + m0, acc[0] + bb0);
      atomicAdd(n.h + (2 * t4 + 1) * 512 + m0, acc[1] + bb0);
      atomicAdd(n.h + (2 * t4) * 512 + m1, acc[2] + bb1);
      atomicAdd(n.h + (2 * t4 + 1) * 512 + m1, acc[3] + bb1);
    }
  }

  // eps = swish(h) @ W3^T + b3, then the clipped DDIM(eta=1) update of x (this CTA's 16 chunk elements)
  static __device__ void phaseO(const Net& n, Frag& f, int step, int t, char* smem) {
    const int c = blockIdx.x; if (c >= FB_KX) return;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    __half* u = reinterpret_cast<__half*>(smem + O_U);
    float* red = reinterpret_cast<float*>(smem + O_RED);
    stage_h<false>(n, 0, u);
    __syncthreads();
    const int kh = ((lane >> 3) & 1) * 8;
    float acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int q = 0; q < 4; q++) {
      uint32_t b0, b1; ldsm2(u + (lane & 7) * USTR + (w * 4 + q) * 16 + kh, b0, b1);
      mma16816(acc, f.r[q], b0, b1);
    }
    reduce8(acc, red, 0, 0);
    if (w == 0) {
      const float* C = n.consts;
      const float ah = C[t], ap = C[t > 0 ? t - 1 : 0];
      const float sa = sqrtf(ah), s1a = sqrtf(1.f - ah);
      const float sig = sqrtf((1.f - ap) / (1.f - ah)) * sqrtf(1.f - ah / ap);
      const float cdir = sqrtf(fmaxf(1.f - ap - sig * sig, 0.f)), sap = sqrtf(ap);
      const float* xsrc = step == 0 ? n.xT : n.x;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int j = c * 16 + g + (e >> 1) * 8, r = 2 * t4 + (e & 1);
        if (j < FB_CH) {
          const float eps = acc[e] + n.b3[j];
          const float x = __ldcg(xsrc + r * FB_CH + j);
          const float x0 = (x - s1a * eps) / sa;
          const float bnd = fminf(fmaxf(x0, -8.f), 8.f);
          const float e2 = (x0 == bnd) ? eps : (x - sa * bnd) / s1a;
          const float x0h = (x - s1a * e2) / sa;
          const float z = n.zs[(step * 8 + r) * FB_CH + j];
          n.x[r * FB_CH + j] = t > 0 ? (sap * x0h + cdir * e2 + sig * z) : x0h;
        }
      }
    }
  }

  // policy.limit: the E-tick window at the delay (clamped as dynamic_slice does), poly3 projector anchored at the last
  // committed command, then bounds and per-tick steps (physical units)
  static __device__ void feasible(const Net& n) {
    const int tid = threadIdx.x; if (tid >= 112) return;
    const int r = tid / 14, d = tid % 14;
    const float* C = n.consts;
    const float am = C[16 + d], ast = C[32 + d], lo = C[48 + d], hi = C[64 + d], stp = C[80 + d];
    const int delay = min(max((int)n.state[28], 0), FB_H - FB_E);
    const float anchor = n.state[14 + d];
    float xr[FB_E];
#pragma unroll
    for (int i = 0; i < FB_E; i++) xr[i] = __ldcg(n.x + r * FB_CH + (delay + i) * 14 + d) * ast + am - anchor;
    float p = anchor;
#pragma unroll
    for (int i = 0; i < FB_E; i++) {
      float y = 0.f;
#pragma unroll
      for (int j = 0; j < FB_E; j++) y += C[128 + i * FB_E + j] * xr[j];
      float tg = fminf(fmaxf(anchor + y, lo), hi);
      tg = fminf(fmaxf(fminf(fmaxf(tg, p - stp), p + stp), lo), hi);
      n.out[r * FB_ED + i * 14 + d] = tg;
      p = tg;
    }
  }
};

// ------------------------------------------------------------------------------------------------ program
template <int BI> struct PrevKS;
template <> struct PrevKS<0> { static constexpr int KS = 1; };
template <int BI> struct Blk {
  static constexpr int ST = BI < 3 ? 0 : BI < 7 ? 1 : BI < 13 ? 2 : 3;
  static constexpr bool FIRST = (BI == 3 || BI == 7 || BI == 13);
  static constexpr int COUT = 64 << ST, CIN = FIRST ? COUT / 2 : COUT, HO = 32 >> ST, S = FIRST ? 2 : 1;
  using CA = std::conditional_t<ST == 0, C0, std::conditional_t<ST == 1, std::conditional_t<FIRST, C1, C3>,
             std::conditional_t<ST == 2, std::conditional_t<FIRST, C4, C6>, std::conditional_t<FIRST, C7, C9>>>>;
  using CB = std::conditional_t<ST == 0, C0, std::conditional_t<ST == 1, std::conditional_t<FIRST, C2, C3>,
             std::conditional_t<ST == 2, std::conditional_t<FIRST, C5, C6>, std::conditional_t<FIRST, C8, C9>>>>;
  static constexpr bool CST1 = (BI > 0) && (PrevKS<BI>::KS > 1);
  using Conv1 = Conv<CIN, COUT, HO, S, 0, false, CA, CST1>;
  using Conv2 = Conv<COUT, COUT, HO, 1, FIRST ? CIN : 0, !FIRST, CB, (CA::KS > 1)>;
};


template <int BI> struct PrevKS { static constexpr int KS = Blk<BI - 1>::CB::KS; };
static constexpr bool HEAD_CST = Blk<15>::CB::KS > 1;

template <int BI>
__device__ __forceinline__ void enc_block(const Net& n, GridBar& bar, char* smem) {
  using B = Blk<BI>;
  // conv1: T[BI] --GN(2BI)--> Y[BI]
  B::Conv2::prefetch(n.conv_w[2 * BI + 1], B::FIRST ? n.proj_w[B::ST - 1] : nullptr);
  B::Conv1::run(n.T[BI], STAT(n, 2 * BI), n.gn_g[2 * BI], n.gn_b[2 * BI], n.conv_w[2 * BI], nullptr, nullptr,
                n.Y[BI], STAT(n, 2 * BI + 1), smem);
  B::Conv2::issue(blockIdx.x, n.conv_w[2 * BI + 1], B::FIRST ? n.proj_w[B::ST - 1] : nullptr, smem);
  bar.sync();
  // conv2: Y[BI] --GN(2BI+1)--> T[BI+1] (+ T[BI] identity or fused 1x1/2 projection of raw T[BI])
  if constexpr (BI < 15) Blk<BI + 1>::Conv1::prefetch(n.conv_w[2 * BI + 2], nullptr);
  else Head<HEAD_KCH, HEAD_CST>::prefetch(n);
  B::Conv2::run(n.Y[BI], STAT(n, 2 * BI + 1), n.gn_g[2 * BI + 1], n.gn_b[2 * BI + 1], n.conv_w[2 * BI + 1],
                B::FIRST ? n.proj_w[B::ST - 1] : nullptr, n.T[BI], n.T[BI + 1], STAT(n, 2 * BI + 2), smem);
  if constexpr (BI < 15) Blk<BI + 1>::Conv1::issue(blockIdx.x, n.conv_w[2 * BI + 2], nullptr, smem);
  bar.sync();
  if constexpr (BI < 15) enc_block<BI + 1>(n, bar, smem);
}

template <int BI>
__device__ __forceinline__ void zero_block(const Net& n) {
  Blk<BI>::Conv1::zero_out(n.Y[BI]); Blk<BI>::Conv2::zero_out(n.T[BI + 1]);
  if constexpr (BI < 15) zero_block<BI + 1>(n);
}

__global__ void __launch_bounds__(NTHR, 1) infer_kernel(const __grid_constant__ Net n) {
  extern __shared__ __align__(128) char smem[];
  GridBar bar; bar.init(n.bar);
  Blk<0>::Conv1::prefetch(n.conv_w[0], nullptr);
  Stem<STEM_PH, STEM_PW>::run(n, smem);
  Blk<0>::Conv1::issue(blockIdx.x, n.conv_w[0], nullptr, smem);
  bar.sync();
  enc_block<0>(n, bar, smem);
  Head<HEAD_KCH, HEAD_CST>::run(n, smem);
  // ---- denoiser
  const uint64_t pol = policy_evict_last();
  Den::Frag f;
  Den::load_A(f, n, pol);
  bar.sync();
  for (int step = 0; step < 10; step++) {
    const int t = 9 - step;
    Den::phaseA(n, f, step, t, smem, pol);
    Den::load_U(f, n, 0, pol);
    bar.sync();
#pragma unroll 1
    for (int b = 0; b < 3; b++) {
      Den::phaseU(n, f, b, smem);
      Den::load_D(f, n, b, pol);
      bar.sync();
      Den::phaseD(n, f, b, smem);
      if (b < 2) Den::load_U(f, n, b + 1, pol); else Den::load_O(f, n, pol);
      bar.sync();
    }
    Den::phaseO(n, f, step, t, smem);
    if (step < 9) Den::load_A(f, n, pol);
    bar.sync();
  }
  // ---- projection + cleanup for the next launch (accumulators/stats back to zero)
  if (blockIdx.x == 0) Den::feasible(n);
  else {
    const int nb = gridDim.x - 1, b = blockIdx.x - 1;
    for (int i = b * NTHR + threadIdx.x; i < 33 * 8; i += nb * NTHR) n.stats[i] = 0.f;
    for (int i = b * NTHR + threadIdx.x; i < 512; i += nb * NTHR) n.head_acc[i] = 0.f;
  }
  zero_block<0>(n);
}

// ------------------------------------------------------------------------------------------------ host API
static constexpr int kSmem() {
  int m = Den::SMEM;
  m = m > Stem<STEM_PH, STEM_PW>::SMEM ? m : Stem<STEM_PH, STEM_PW>::SMEM;
  m = m > (HEAD_KCH + 2048 + 16) * 4 ? m : (HEAD_KCH + 2048 + 16) * 4;
#define MX(B) m = m > Blk<B>::Conv1::SMEM ? m : Blk<B>::Conv1::SMEM; m = m > Blk<B>::Conv2::SMEM ? m : Blk<B>::Conv2::SMEM;
  MX(0) MX(3) MX(4) MX(7) MX(8) MX(13) MX(14)
#undef MX
  return m;
}

struct Runtime {
  Net net; int dev, grid, smem; size_t blob_bytes;
  char* blob; uint8_t* img; float *state, *xT, *zs, *out;
  cudaStream_t stream; cudaGraphExec_t graph;
};

extern "C" {

// The tuned tile of conv kind K0..K9 (field 0: COT, 1: KS), for the weight packer.
int rt_tile(int kind, int field) {
  static const int t[10][7] = {{CFG_K0}, {CFG_K1}, {CFG_K2}, {CFG_K3}, {CFG_K4}, {CFG_K5}, {CFG_K6}, {CFG_K7}, {CFG_K8}, {CFG_K9}};
  return t[kind][2 + field];
}

// The kernel on device `dev` reading a packed blob (`n_bytes`, 130 entries at `off`), on its own highest-priority
// stream, captured once as a CUDA graph over fixed I/O buffers.
void* rt_create(int dev, size_t n_bytes, const long long* off) {
  if (cudaSetDevice(dev) != cudaSuccess) return nullptr;
  Runtime* r = new Runtime(); r->dev = dev; r->blob_bytes = n_bytes;
  if (cudaMalloc(&r->blob, n_bytes) != cudaSuccess) return nullptr;
  Net& n = r->net;
  auto P = [&](int i) { return (const void*)(r->blob + off[i]); };
  n.stem_w = (const uint4*)P(0);
  for (int i = 0; i < 32; i++) n.conv_w[i] = (const uint4*)P(1 + i);
  for (int i = 0; i < 3; i++) n.proj_w[i] = (const uint4*)P(33 + i);
  for (int i = 0; i < 33; i++) { n.gn_g[i] = (const float*)P(36 + i); n.gn_b[i] = (const float*)P(69 + i); }
  n.head_w = (const __half*)P(102); n.head_b = (const float*)P(103); n.head_lng = (const float*)P(104); n.head_lnb = (const float*)P(105);
  n.Wa = (const uint4*)P(106); n.Ws = (const uint4*)P(107);
  for (int b = 0; b < 3; b++) {
    n.W1[b] = (const uint4*)P(108 + b); n.W2[b] = (const uint4*)P(111 + b);
    n.b1[b] = (const float*)P(115 + b); n.b2[b] = (const float*)P(118 + b);
    n.lng[b] = (const float*)P(122 + b); n.lnb[b] = (const float*)P(125 + b);
  }
  n.W3 = (const uint4*)P(114); n.b3 = (const float*)P(121); n.Ct = (const float*)P(128); n.consts = (const float*)P(129);
  size_t sz[33], tot = 0;
  for (int i = 0; i <= 16; i++) { const int st = i <= 3 ? 0 : i <= 7 ? 1 : i <= 13 ? 2 : 3; sz[i] = (size_t)(32 >> st) * (32 >> st) * (64 << st); }
  for (int i = 0; i < 16; i++) { const int st = i < 3 ? 0 : i < 7 ? 1 : i < 13 ? 2 : 3; sz[17 + i] = (size_t)(32 >> st) * (32 >> st) * (64 << st); }
  for (int i = 0; i < 33; i++) tot += sz[i] * 4;
  tot += 33 * 8 * 4 + 512 * 4 + 8 * 512 * 4 + 8 * 2048 * 2 + 8 * FB_CH * 4 + 512 * 4 + 64 + 33 * 256 + 10 * 256;
  char* p;
  if (cudaMalloc(&p, tot) != cudaSuccess || cudaMemset(p, 0, tot) != cudaSuccess) return nullptr;
  auto take = [&](size_t b) { char* q = p; p += (b + 255) / 256 * 256; return q; };
  for (int i = 0; i <= 16; i++) n.T[i] = (float*)take(sz[i] * 4);
  for (int i = 0; i < 16; i++) n.Y[i] = (float*)take(sz[17 + i] * 4);
  n.stats = (float*)take(33 * 8 * 4); n.head_acc = (float*)take(512 * 4); n.h = (float*)take(8 * 512 * 4);
  n.v = (__half*)take(8 * 2048 * 2); n.x = (float*)take(8 * FB_CH * 4); n.hs = (float*)take(512 * 4);
  n.bar = (unsigned long long*)take(64);
  if (cudaMalloc(&r->img, 128 * 128 * 9) != cudaSuccess || cudaMalloc(&r->state, 29 * 4) != cudaSuccess ||
      cudaMalloc(&r->xT, 8 * FB_CH * 4) != cudaSuccess || cudaMalloc(&r->zs, 10 * 8 * FB_CH * 4) != cudaSuccess ||
      cudaMalloc(&r->out, 8 * FB_ED * 4) != cudaSuccess) return nullptr;
  n.img = r->img; n.state = r->state; n.xT = r->xT; n.zs = r->zs; n.out = r->out;
  r->smem = kSmem();
  cudaFuncSetAttribute(infer_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, r->smem);
  int sms, per; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, infer_kernel, NTHR, r->smem);
  if (per < 1) { fprintf(stderr, "rt_create: kernel does not fit an SM\n"); return nullptr; }
  r->grid = sms;
  int lo, hi; cudaDeviceGetStreamPriorityRange(&lo, &hi);
  if (cudaStreamCreateWithPriority(&r->stream, cudaStreamNonBlocking, hi) != cudaSuccess) return nullptr;
  cudaGraph_t g;
  void* args[] = {&r->net};
  if (cudaStreamBeginCapture(r->stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return nullptr;
  const cudaError_t e = cudaLaunchCooperativeKernel((void*)infer_kernel, dim3(r->grid), dim3(NTHR), args, r->smem, r->stream);
  if (cudaStreamEndCapture(r->stream, &g) != cudaSuccess || e != cudaSuccess) return nullptr;
  if (cudaGraphInstantiate(&r->graph, g, 0) != cudaSuccess) return nullptr;
  cudaGraphDestroy(g);
  return r;
}

// New weights from a packed device blob, in stream order: earlier requests read the old weights, later ones the new.
int rt_install(void* h, const void* blob) {
  Runtime* r = (Runtime*)h;
  cudaSetDevice(r->dev);
  cudaMemcpyAsync(r->blob, blob, r->blob_bytes, cudaMemcpyDeviceToDevice, r->stream);
  return (int)cudaStreamSynchronize(r->stream);
}

// One request from host buffers: img (128,128,9) uint8, state (29), xT (8,H*14), zs (10,8,H*14) -> out (8,E*14).
int rt_run(void* h, const uint8_t* img, const float* state, const float* xT, const float* zs, float* out) {
  Runtime* r = (Runtime*)h;
  cudaSetDevice(r->dev);
  cudaMemcpyAsync(r->img, img, 128 * 128 * 9, cudaMemcpyHostToDevice, r->stream);
  cudaMemcpyAsync(r->state, state, 29 * 4, cudaMemcpyHostToDevice, r->stream);
  cudaMemcpyAsync(r->xT, xT, 8 * FB_CH * 4, cudaMemcpyHostToDevice, r->stream);
  cudaMemcpyAsync(r->zs, zs, 10 * 8 * FB_CH * 4, cudaMemcpyHostToDevice, r->stream);
  cudaGraphLaunch(r->graph, r->stream);
  cudaMemcpyAsync(out, r->out, 8 * FB_ED * 4, cudaMemcpyDeviceToHost, r->stream);
  return (int)cudaStreamSynchronize(r->stream);
}

const char* rt_error() { return cudaGetErrorString(cudaGetLastError()); }
}
