// BC microbatch of the image encoder (networks.Encoder: pre-activation ResNet-34, GroupNorm(4), 3 cameras 128x128,
// 512-d latent) on sm_86: forward and backward with CUTLASS 2.x implicit-GEMM convolutions (fp16 operands, fp32
// accumulation, per-layer autotuned kernel and split-K), fused per-(sample, group) GroupNorm kernels, fused colour
// jitter + ImageNet normalization + padding of the uint8 input, maxpool, CUTLASS GEMMs for the head Dense and fused
// LayerNorm + tanh. GroupNorm statistics, weight gradients and the parameter copy P stay fp32; activation gradients are
// fp16 with a static loss scale.
//
// Two XLA custom calls, one runtime per (device, microbatch size), found by the current device and backend_config N:
//   bc_fwd:  {106 encoder leaves, uint8 images (N,128,128,9), jitter factors (N,3,4)} -> z (N,512)
//   bc_bwd:  {dz (N,512), 106 gradient sums} -> the sums + dL/dleaves, in place (outputs alias the sums)
// The forward leaves its activations in the runtime for the backward of the same microbatch (same device and stream).
//
// Packed parameter layout (P, fp32): conv filters KRSC [stem (Cin padded 9 -> 16), block i Conv_0, Conv_1 for
// i = 0..15, projections Conv_2 of blocks 3, 7, 13], GroupNorm (scale, bias) x 33, head Dense kernel (8192 x 512,
// input-major), Dense bias, LayerNorm scale, LayerNorm bias. The leaves come in exactly this order (fast/bc.py).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include "bc_conv.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/numeric_types.h"

using T = cutlass::half_t;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)

struct BlockShape { int cin, cout, hi, ho, s; bool first; };
static BlockShape block_shape(int i) {
  const int st = i < 3 ? 0 : i < 7 ? 1 : i < 13 ? 2 : 3;
  const bool first = (i == 3 || i == 7 || i == 13);
  const int cout = 64 << st, ho = 32 >> st;
  return {first ? cout / 2 : cout, cout, first ? ho * 2 : ho, ho, first ? 2 : 1, first};
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* sh) {   // sh: >= NT/32 floats; every thread gets the sum
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; i++) s += sh[i];
  return s;
}
__device__ __forceinline__ void st4(T* p, float a, float b, float c, float d) {
  T v[4] = {T(a), T(b), T(c), T(d)};
  *reinterpret_cast<uint2*>(p) = *reinterpret_cast<uint2*>(v);
}
__device__ __forceinline__ float4 ld4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 ld4(const T* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p); const T* v = reinterpret_cast<const T*>(&u);
  return make_float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}

// per (camera, sample): mean gray level of clip(x * brightness), the contrast pivot of policy.jitter
__global__ void jitter_mean(const uint8_t* img, const float* jit, float* mean) {
  const int cam = blockIdx.x, n = blockIdx.y;
  const float fb = jit[(n * 3 + cam) * 4 + 0];
  const uint8_t* p = img + (size_t)n * 128 * 128 * 9 + cam * 3;
  float s = 0.f;
  for (int i = threadIdx.x; i < 128 * 128; i += 512) {
    const float r = fminf(fmaxf(p[i * 9] / 255.f * fb, 0.f), 1.f), g = fminf(fmaxf(p[i * 9 + 1] / 255.f * fb, 0.f), 1.f),
                b = fminf(fmaxf(p[i * 9 + 2] / 255.f * fb, 0.f), 1.f);
    s += .299f * r + .587f * g + .114f * b;
  }
  __shared__ float sh[16];
  s = block_sum<512>(s, sh);
  if (threadIdx.x == 0) mean[n * 3 + cam] = s / (128.f * 128.f);
}

// policy.jitter (brightness, contrast, saturation, hue) + ImageNet normalization, written as fp16 into the zero-padded
// stem input (N,133,133,16): spatial pad (2,3) of the SAME 7x7/2 conv, channels 9 -> 16.
__global__ void jitter_apply(const uint8_t* img, const float* jit, const float* mean, T* out) {
  const int y = blockIdx.x, n = blockIdx.y, x = threadIdx.x;
  const uint8_t* p = img + (((size_t)n * 128 + y) * 128 + x) * 9;
  T* o = out + (((size_t)n * 133 + y + 2) * 133 + x + 2) * 16;
  const float M[3] = {.485f, .456f, .406f}, S[3] = {.229f, .224f, .225f};
  float v[16];
#pragma unroll
  for (int cam = 0; cam < 3; cam++) {
    const float* f = jit + (n * 3 + cam) * 4;
    const float fb = f[0], fc = f[1], fs = f[2], th = f[3], mu = mean[n * 3 + cam];
    float r = p[cam * 3] / 255.f, g = p[cam * 3 + 1] / 255.f, b = p[cam * 3 + 2] / 255.f;
    r = fminf(fmaxf(r * fb, 0.f), 1.f); g = fminf(fmaxf(g * fb, 0.f), 1.f); b = fminf(fmaxf(b * fb, 0.f), 1.f);
    r = fminf(fmaxf((r - mu) * fc + mu, 0.f), 1.f); g = fminf(fmaxf((g - mu) * fc + mu, 0.f), 1.f); b = fminf(fmaxf((b - mu) * fc + mu, 0.f), 1.f);
    const float gr = .299f * r + .587f * g + .114f * b;
    r = fminf(fmaxf((r - gr) * fs + gr, 0.f), 1.f); g = fminf(fmaxf((g - gr) * fs + gr, 0.f), 1.f); b = fminf(fmaxf((b - gr) * fs + gr, 0.f), 1.f);
    const float Y = .299f * r + .587f * g + .114f * b, I = .596f * r - .274f * g - .322f * b, Q = .211f * r - .523f * g + .312f * b;
    float cs, sn; sincosf(th, &sn, &cs);
    const float I2 = I * cs - Q * sn, Q2 = I * sn + Q * cs;
    // inverse of the YIQ matrix
    r = fminf(fmaxf(0.99999994f * Y + 0.95617068f * I2 + 0.62143254f * Q2, 0.f), 1.f);
    g = fminf(fmaxf(Y - 0.27268860f * I2 - 0.64681321f * Q2, 0.f), 1.f);
    b = fminf(fmaxf(Y - 1.10374403f * I2 + 1.70062315f * Q2, 0.f), 1.f);
    v[cam * 3] = (r - M[0]) / S[0]; v[cam * 3 + 1] = (g - M[1]) / S[1]; v[cam * 3 + 2] = (b - M[2]) / S[2];
  }
#pragma unroll
  for (int c = 9; c < 16; c++) v[c] = 0.f;
  st4(o, v[0], v[1], v[2], v[3]); st4(o + 4, v[4], v[5], v[6], v[7]); st4(o + 8, v[8], v[9], v[10], v[11]); st4(o + 12, v[12], v[13], v[14], v[15]);
}

// maxpool 3x3/2, SAME (pad 0 low, 1 high, -inf): c0 (N,64,64,64) -> x0 (N,32,32,64), plus the window index (0..8,
// row-major) of the first maximal element per output, for the backward
__global__ void maxpool_fwd(const T* c0, T* x0, uint8_t* arg, int N) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)N * 32 * 32 * 16) return;
  const int c4 = i % 16, px = (i / 16) % 32, py = (i / 512) % 32; const size_t n = i / (512 * 32);
  float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}; int w[4] = {0, 0, 0, 0};
  for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
    const int y = 2 * py + a, x = 2 * px + b;
    if (y < 64 && x < 64) {
      const float4 v = ld4(c0 + ((n * 64 + y) * 64 + x) * 64 + c4 * 4);
      const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; k++) if (vv[k] > m[k]) { m[k] = vv[k]; w[k] = a * 3 + b; }
    }
  }
  const size_t o = ((n * 32 + py) * 32 + px) * 64 + c4 * 4;
  st4(x0 + o, m[0], m[1], m[2], m[3]);
  *reinterpret_cast<uchar4*>(arg + o) = make_uchar4(w[0], w[1], w[2], w[3]);
}
// the gradient goes to the saved argmax of each window, gathered per conv pixel (at most 4 windows contain it)
__global__ void maxpool_bwd(const uint8_t* arg, const float* dx0, T* dc0, int N) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)N * 64 * 64 * 16) return;
  const int c4 = i % 16, x = (i / 16) % 64, y = (i / 1024) % 64; const size_t n = i / (1024 * 64);
  float g[4] = {0.f, 0.f, 0.f, 0.f};
  const int py0 = y >= 1 ? (y - 1) / 2 : 0, py1 = min(31, y / 2), px0 = x >= 1 ? (x - 1) / 2 : 0, px1 = min(31, x / 2);
  for (int py = py0; py <= py1; py++)
    for (int px = px0; px <= px1; px++) {
      const size_t o = ((n * 32 + py) * 32 + px) * 64 + c4 * 4;
      const uchar4 w = *reinterpret_cast<const uchar4*>(arg + o);
      const int me = (y - 2 * py) * 3 + (x - 2 * px);
      const float4 d = ld4(dx0 + o);
      if (w.x == me) g[0] += d.x; if (w.y == me) g[1] += d.y; if (w.z == me) g[2] += d.z; if (w.w == me) g[3] += d.w;
    }
  st4(dc0 + i * 4, g[0], g[1], g[2], g[3]);
}

// GroupNorm(4) forward per (group, sample) CTA: two-pass statistics in registers, then a = relu(gamma * xhat + beta)
// (optionally into a buffer padded by one row/col for the following stride-2 SAME conv) and an optional copy of x
// (the input of the 1x1 projection).
template <int C, int HW, bool PAD>
__global__ void __launch_bounds__(512) gn_fwd(const T* x, T* a, T* xb, float2* stats, const float* gamma, const float* beta) {
  constexpr int CG = C / 4, CG4 = CG / 4, E4 = HW * CG4, V = E4 / 512, W = (HW == 1024 ? 32 : HW == 256 ? 16 : HW == 64 ? 8 : 4);
  static_assert(E4 % 512 == 0, "group size");
  const int g = blockIdx.x, n = blockIdx.y, t = threadIdx.x;
  __shared__ float sh[16];
  float4 v[V];
  const T* xs = x + (size_t)n * HW * C + g * CG;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < V; k++) {
    const int e = t + k * 512, pix = e / CG4, c4 = e % CG4;
    v[k] = ld4(xs + (size_t)pix * C + c4 * 4);
    s += (v[k].x + v[k].y) + (v[k].z + v[k].w);
  }
  const float mean = block_sum<512>(s, sh) * (1.f / (HW * CG));
  float q = 0.f;
#pragma unroll
  for (int k = 0; k < V; k++) {
    const float a0 = v[k].x - mean, a1 = v[k].y - mean, a2 = v[k].z - mean, a3 = v[k].w - mean;
    q += (a0 * a0 + a1 * a1) + (a2 * a2 + a3 * a3);
  }
  const float rstd = rsqrtf(block_sum<512>(q, sh) * (1.f / (HW * CG)) + 1e-6f);
  if (t == 0) stats[n * 4 + g] = make_float2(mean, rstd);
  const int c4 = t % CG4, ch = g * CG + c4 * 4;   // fixed channel quad per thread (512 % CG4 == 0)
  const float4 ga = *reinterpret_cast<const float4*>(gamma + ch), be = *reinterpret_cast<const float4*>(beta + ch);
#pragma unroll
  for (int k = 0; k < V; k++) {
    const int e = t + k * 512, pix = e / CG4, py = pix / W, px = pix % W;
    const size_t o = PAD ? ((((size_t)n * (W + 1) + py) * (W + 1) + px) * C + ch) : (((size_t)n * HW + pix) * C + ch);
    st4(a + o, fmaxf((v[k].x - mean) * rstd * ga.x + be.x, 0.f), fmaxf((v[k].y - mean) * rstd * ga.y + be.y, 0.f),
        fmaxf((v[k].z - mean) * rstd * ga.z + be.z, 0.f), fmaxf((v[k].w - mean) * rstd * ga.w + be.w, 0.f));
    if (xb) st4(xb + ((size_t)n * HW + pix) * C + ch, v[k].x, v[k].y, v[k].z, v[k].w);
  }
}

// GroupNorm(4) + ReLU backward per (group, sample): da (padded if PAD) -> dx = GN'(relu'(da)) [+ add], written fp32
// (dxf, optional) and fp16 (dxb); dgamma/dbeta reduced per CTA in shared memory, one atomic per channel.
template <int C, int HW, bool PAD, typename TD = T>
__global__ void __launch_bounds__(512) gn_bwd(const TD* da, const T* x, const float2* stats, const float* gamma,
                                              const float* beta, const float* add, float* dxf, T* dxb, float* dgamma, float* dbeta) {
  constexpr int CG = C / 4, CG4 = CG / 4, E4 = HW * CG4, V = E4 / 512, W = (HW == 1024 ? 32 : HW == 256 ? 16 : HW == 64 ? 8 : 4);
  const int g = blockIdx.x, n = blockIdx.y, t = threadIdx.x;
  __shared__ float sh[16];
  __shared__ float4 red[512];
  const float2 st = stats[n * 4 + g];
  const float mean = st.x, rstd = st.y;
  const int c4 = t % CG4, ch = g * CG + c4 * 4;
  const float4 ga = *reinterpret_cast<const float4*>(gamma + ch), be = *reinterpret_cast<const float4*>(beta + ch);
  float4 xh[V], dh[V];
  float s1 = 0.f, s2 = 0.f;
  float4 dg = make_float4(0, 0, 0, 0), db = make_float4(0, 0, 0, 0);
#pragma unroll
  for (int k = 0; k < V; k++) {
    const int e = t + k * 512, pix = e / CG4, py = pix / W, px = pix % W;
    const float4 xv = ld4(x + ((size_t)n * HW + pix) * C + ch);
    const size_t o = PAD ? ((((size_t)n * (W + 1) + py) * (W + 1) + px) * C + ch) : (((size_t)n * HW + pix) * C + ch);
    const float4 dv = ld4(da + o);
    float4 h = make_float4((xv.x - mean) * rstd, (xv.y - mean) * rstd, (xv.z - mean) * rstd, (xv.w - mean) * rstd);
    float4 dy = make_float4(h.x * ga.x + be.x > 0.f ? dv.x : 0.f, h.y * ga.y + be.y > 0.f ? dv.y : 0.f,
                            h.z * ga.z + be.z > 0.f ? dv.z : 0.f, h.w * ga.w + be.w > 0.f ? dv.w : 0.f);
    dg.x += dy.x * h.x; dg.y += dy.y * h.y; dg.z += dy.z * h.z; dg.w += dy.w * h.w;
    db.x += dy.x; db.y += dy.y; db.z += dy.z; db.w += dy.w;
    float4 d = make_float4(dy.x * ga.x, dy.y * ga.y, dy.z * ga.z, dy.w * ga.w);
    s1 += (d.x + d.y) + (d.z + d.w); s2 += (d.x * h.x + d.y * h.y) + (d.z * h.z + d.w * h.w);
    xh[k] = h; dh[k] = d;
  }
  const float m1 = block_sum<512>(s1, sh) * (1.f / (HW * CG));
  const float m2 = block_sum<512>(s2, sh) * (1.f / (HW * CG));
#pragma unroll
  for (int k = 0; k < V; k++) {
    const int e = t + k * 512, pix = e / CG4;
    const size_t o = ((size_t)n * HW + pix) * C + ch;
    float4 r = make_float4(rstd * (dh[k].x - m1 - xh[k].x * m2), rstd * (dh[k].y - m1 - xh[k].y * m2),
                           rstd * (dh[k].z - m1 - xh[k].z * m2), rstd * (dh[k].w - m1 - xh[k].w * m2));
    if (add) { const float4 a4 = *reinterpret_cast<const float4*>(add + o); r.x += a4.x; r.y += a4.y; r.z += a4.z; r.w += a4.w; }
    if (dxf) *reinterpret_cast<float4*>(dxf + o) = r;
    st4(dxb + o, r.x, r.y, r.z, r.w);
  }
  // dgamma/dbeta: threads t, t + CG4, ... share a channel quad
  red[t] = dg; __syncthreads();
  if (t < CG4) {
    float4 a = make_float4(0, 0, 0, 0);
    for (int i = t; i < 512; i += CG4) { a.x += red[i].x; a.y += red[i].y; a.z += red[i].z; a.w += red[i].w; }
    atomicAdd(dgamma + ch, a.x); atomicAdd(dgamma + ch + 1, a.y); atomicAdd(dgamma + ch + 2, a.z); atomicAdd(dgamma + ch + 3, a.w);
  }
  __syncthreads();
  red[t] = db; __syncthreads();
  if (t < CG4) {
    float4 a = make_float4(0, 0, 0, 0);
    for (int i = t; i < 512; i += CG4) { a.x += red[i].x; a.y += red[i].y; a.z += red[i].z; a.w += red[i].w; }
    atomicAdd(dbeta + ch, a.x); atomicAdd(dbeta + ch + 1, a.y); atomicAdd(dbeta + ch + 2, a.z); atomicAdd(dbeta + ch + 3, a.w);
  }
}

// head: d = a_h @ W (GEMM output) + b -> LayerNorm -> tanh; one CTA (512 threads) per row
__global__ void __launch_bounds__(512) ln_tanh_fwd(const float* d, const float* b, const float* g, const float* be, float* z) {
  __shared__ float sh[16];
  const int n = blockIdx.x, t = threadIdx.x;
  const float v = d[n * 512 + t] + b[t];
  const float mean = block_sum<512>(v, sh) * (1.f / 512.f);
  const float var = block_sum<512>((v - mean) * (v - mean), sh) * (1.f / 512.f);
  z[n * 512 + t] = tanhf((v - mean) * rsqrtf(var + 1e-6f) * g[t] + be[t]);
}
__global__ void __launch_bounds__(512) ln_tanh_bwd(const float* d, const float* b, const float* g, const float* be,
                                                   const float* dz, float scale, T* ddb, float* db, float* dg, float* dbe) {
  __shared__ float sh[16];
  const int n = blockIdx.x, t = threadIdx.x;
  const float v = d[n * 512 + t] + b[t];
  const float mean = block_sum<512>(v, sh) * (1.f / 512.f);
  const float var = block_sum<512>((v - mean) * (v - mean), sh) * (1.f / 512.f);
  const float rstd = rsqrtf(var + 1e-6f), h = (v - mean) * rstd;
  const float zz = tanhf(h * g[t] + be[t]);
  const float dt = dz[n * 512 + t] * scale * (1.f - zz * zz);
  atomicAdd(dg + t, dt * h); atomicAdd(dbe + t, dt);
  const float dh = dt * g[t];
  const float m1 = block_sum<512>(dh, sh) * (1.f / 512.f), m2 = block_sum<512>(dh * h, sh) * (1.f / 512.f);
  const float dd = rstd * (dh - m1 - h * m2);
  atomicAdd(db + t, dd);
  ddb[n * 512 + t] = T(dd);
}
__global__ void scale_kernel(float* g, size_t n, float s) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) g[i] *= s;
}

using RM = cutlass::layout::RowMajor;
using CM = cutlass::layout::ColumnMajor;
template <class LA, class LB, bool SPLIT>
using HGemm = cutlass::gemm::device::Gemm<T, LA, T, LB, float, RM, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<float, 4, float, float>, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3, 8, 8, SPLIT>;
using GemmFwd = HGemm<RM, RM, true>;    // d(N,512) = a(N,8192) W(8192,512)
using GemmDA = HGemm<RM, CM, false>;    // da(N,8192) = dd(N,512) W^T
using GemmDW = HGemm<CM, RM, false>;    // dW(8192,512) += a^T dd

template <class G>
static int gemm(int M, int N, int K, const T* A, int lda, const T* B, int ldb, const float* C, int ldc, float* D, int ldd,
                float alpha, float beta, int split, void* ws, cudaStream_t st) {
  typename G::Arguments args({M, N, K}, {A, lda}, {B, ldb}, {C, ldc}, {D, ldd}, {alpha, beta}, split);
  G op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return 11;
  if (op.initialize(args, ws, st) != cutlass::Status::kSuccess) return 12;
  return op(st) == cutlass::Status::kSuccess ? 0 : 13;
}

constexpr int kLeaves = 36 + 66 + 4;
struct Leaf { const float* p; int R, S, C, Cp, K, off; };
struct Leaves { Leaf l[kLeaves]; };

struct ConvLayer {
  ConvShape s;             // forward shape (A = input activation, explicit padding folded in)
  size_t w_off;            // filter offset in P (KRSC)
  int kf = -1, kd = -1, kw = -1, sd = 1, sw = 1, sf = 1;   // kernel index and split-K per op
  int f16 = 0, d16 = 0;    // fprop / dgrad output is fp16 (else fp32)
};

struct BC {
  int N;
  std::vector<ConvLayer> conv;   // 0 stem, 1 + 2i Conv_0, 2 + 2i Conv_1, 33..35 projections
  size_t n_par, gn_off[33], head_w, head_b, ln_g, ln_b;
  Leaves desc;
  float *P, *G; T* WB;
  T* img; float* jmean; T* c0; uint8_t* parg; T* dc0;
  T* x[17]; T* a1[16]; T* y1[16]; T* a2[16]; T* xb[16]; T* r[16];
  float2* st1[16]; float2* st2[16];
  T* ah; float2* sth; float* dpre; float* z;
  float* gx; T* gxb; float* gx2; T* gxb2;   // ping-pong residual-stream gradients (fp32 + fp16)
  T* gda; T* gdy; float* gdah; T* gddb;
  void* ws; size_t ws_bytes;
  const ConvKernel *kf, *kd, *kw; int nf, nd, nw;
  cudaStream_t stream, cap;
  float loss_scale;
  uint8_t* img_in; float* jf_in; float* dz_in;
  cudaGraphExec_t gfwd = nullptr, gbwd = nullptr;
};

static bool out16(const ConvLayer& L, int op) { return op == 0 ? L.f16 : op == 1 ? L.d16 : false; }

static int run_conv(BC* b, int op, ConvLayer& L, const void* A, const void* B, const void* C, void* D, float beta) {
  const ConvKernel* k = op == 0 ? b->kf : op == 1 ? b->kd : b->kw;
  const int idx = op == 0 ? L.kf : op == 1 ? L.kd : L.kw, split = op == 0 ? L.sf : op == 1 ? L.sd : L.sw;
  if (idx < 0) return 21;
  const int e = k[idx].run(L.s, split, A, B, C, D, 1.f, beta, b->ws, b->stream);
  if (e) fprintf(stderr, "conv op %d kernel %s failed %d (N%d H%d C%d K%d R%d s%d)\n", op, k[idx].name, e, L.s.N, L.s.H, L.s.C, L.s.K, L.s.R, L.s.stride);
  return e;
}

static int forward(BC* b) {
  const int N = b->N; cudaStream_t st = b->stream; int e;
  jitter_mean<<<dim3(3, N), 512, 0, st>>>(b->img_in, b->jf_in, b->jmean);
  jitter_apply<<<dim3(128, N), 128, 0, st>>>(b->img_in, b->jf_in, b->jmean, b->img);
  if ((e = run_conv(b, 0, b->conv[0], b->img, b->WB + b->conv[0].w_off, nullptr, b->c0, 0.f))) return e;
  maxpool_fwd<<<(N * 32 * 32 * 16 + 255) / 256, 256, 0, st>>>(b->c0, b->x[0], b->parg, N);
  for (int i = 0; i < 16; i++) {
    const BlockShape bs = block_shape(i);
    const float* g1 = b->P + b->gn_off[2 * i]; const float* g2 = b->P + b->gn_off[2 * i + 1];
    const dim3 grid(4, N);
    switch (i) {   // GroupNorm_0 on the block input x[i]
      case 0: case 1: case 2: gn_fwd<64, 1024, false><<<grid, 512, 0, st>>>(b->x[i], b->a1[i], nullptr, b->st1[i], g1, g1 + 64); break;
      case 3: gn_fwd<64, 1024, true><<<grid, 512, 0, st>>>(b->x[i], b->a1[i], b->xb[i], b->st1[i], g1, g1 + 64); break;
      case 4: case 5: case 6: gn_fwd<128, 256, false><<<grid, 512, 0, st>>>(b->x[i], b->a1[i], nullptr, b->st1[i], g1, g1 + 128); break;
      case 7: gn_fwd<128, 256, true><<<grid, 512, 0, st>>>(b->x[i], b->a1[i], b->xb[i], b->st1[i], g1, g1 + 128); break;
      case 13: gn_fwd<256, 64, true><<<grid, 512, 0, st>>>(b->x[i], b->a1[i], b->xb[i], b->st1[i], g1, g1 + 256); break;
      case 14: case 15: gn_fwd<512, 16, false><<<grid, 512, 0, st>>>(b->x[i], b->a1[i], nullptr, b->st1[i], g1, g1 + 512); break;
      default: gn_fwd<256, 64, false><<<grid, 512, 0, st>>>(b->x[i], b->a1[i], nullptr, b->st1[i], g1, g1 + 256); break;
    }
    ConvLayer& L1 = b->conv[1 + 2 * i]; ConvLayer& L2 = b->conv[2 + 2 * i];
    if ((e = run_conv(b, 0, L1, b->a1[i], b->WB + L1.w_off, nullptr, b->y1[i], 0.f))) return e;
    switch (bs.cout) {   // GroupNorm_1 on y1
      case 64: gn_fwd<64, 1024, false><<<grid, 512, 0, st>>>(b->y1[i], b->a2[i], nullptr, b->st2[i], g2, g2 + 64); break;
      case 128: gn_fwd<128, 256, false><<<grid, 512, 0, st>>>(b->y1[i], b->a2[i], nullptr, b->st2[i], g2, g2 + 128); break;
      case 256: gn_fwd<256, 64, false><<<grid, 512, 0, st>>>(b->y1[i], b->a2[i], nullptr, b->st2[i], g2, g2 + 256); break;
      default: gn_fwd<512, 16, false><<<grid, 512, 0, st>>>(b->y1[i], b->a2[i], nullptr, b->st2[i], g2, g2 + 512); break;
    }
    const T* res = b->x[i];
    if (bs.first) {
      ConvLayer& Lp = b->conv[33 + (i == 3 ? 0 : i == 7 ? 1 : 2)];
      if ((e = run_conv(b, 0, Lp, b->xb[i], b->WB + Lp.w_off, nullptr, b->r[i], 0.f))) return e;
      res = b->r[i];
    }
    if ((e = run_conv(b, 0, L2, b->a2[i], b->WB + L2.w_off, res, b->x[i + 1], 1.f))) return e;
  }
  const float* gh = b->P + b->gn_off[32];
  gn_fwd<512, 16, false><<<dim3(4, N), 512, 0, st>>>(b->x[16], b->ah, nullptr, b->sth, gh, gh + 512);
  if ((e = gemm<GemmFwd>(N, 512, 8192, b->ah, 8192, b->WB + b->head_w, 512, nullptr, 512, b->dpre, 512, 1.f, 0.f, 16, b->ws, st))) return e;
  ln_tanh_fwd<<<N, 512, 0, st>>>(b->dpre, b->P + b->head_b, b->P + b->ln_g, b->P + b->ln_b, b->z);
  return (int)cudaGetLastError();
}

// G = loss_scale * dL/dP from dz; the caller unscales
static int backward(BC* b) {
  const int N = b->N; cudaStream_t st = b->stream; int e;
  float* G = b->G;
  CK(cudaMemsetAsync(G, 0, b->n_par * 4, st));
  ln_tanh_bwd<<<N, 512, 0, st>>>(b->dpre, b->P + b->head_b, b->P + b->ln_g, b->P + b->ln_b, b->dz_in, b->loss_scale, b->gddb,
                                 G + b->head_b, G + b->ln_g, G + b->ln_b);
  if ((e = gemm<GemmDW>(8192, 512, N, b->ah, 8192, b->gddb, 512, G + b->head_w, 512, G + b->head_w, 512, 1.f, 1.f, 1, b->ws, st))) return e;
  if ((e = gemm<GemmDA>(N, 8192, 512, b->gddb, 512, b->WB + b->head_w, 512, nullptr, 8192, b->gdah, 8192, 1.f, 0.f, 1, b->ws, st))) return e;
  const float* gh = b->P + b->gn_off[32];
  float* gx = b->gx; T* gxb = b->gxb; float* gxn = b->gx2; T* gxbn = b->gxb2;
  gn_bwd<512, 16, false, float><<<dim3(4, N), 512, 0, st>>>(b->gdah, b->x[16], b->sth, gh, gh + 512, nullptr, gx, gxb,
                                                            G + b->gn_off[32], G + b->gn_off[32] + 512);
  for (int i = 15; i >= 0; i--) {
    const BlockShape bs = block_shape(i);
    ConvLayer& L1 = b->conv[1 + 2 * i]; ConvLayer& L2 = b->conv[2 + 2 * i];
    const float* g1 = b->P + b->gn_off[2 * i]; const float* g2 = b->P + b->gn_off[2 * i + 1];
    float* dg1 = G + b->gn_off[2 * i]; float* dg2 = G + b->gn_off[2 * i + 1];
    const dim3 grid(4, N);
    if ((e = run_conv(b, 1, L2, gxb, b->WB + L2.w_off, nullptr, b->gda, 0.f))) return e;
    if ((e = run_conv(b, 2, L2, gxb, b->a2[i], G + L2.w_off, G + L2.w_off, 1.f))) return e;
    switch (bs.cout) {   // GroupNorm_1 backward -> dy1
      case 64: gn_bwd<64, 1024, false><<<grid, 512, 0, st>>>(b->gda, b->y1[i], b->st2[i], g2, g2 + 64, nullptr, nullptr, b->gdy, dg2, dg2 + 64); break;
      case 128: gn_bwd<128, 256, false><<<grid, 512, 0, st>>>(b->gda, b->y1[i], b->st2[i], g2, g2 + 128, nullptr, nullptr, b->gdy, dg2, dg2 + 128); break;
      case 256: gn_bwd<256, 64, false><<<grid, 512, 0, st>>>(b->gda, b->y1[i], b->st2[i], g2, g2 + 256, nullptr, nullptr, b->gdy, dg2, dg2 + 256); break;
      default: gn_bwd<512, 16, false><<<grid, 512, 0, st>>>(b->gda, b->y1[i], b->st2[i], g2, g2 + 512, nullptr, nullptr, b->gdy, dg2, dg2 + 512); break;
    }
    if ((e = run_conv(b, 2, L1, b->gdy, b->a1[i], G + L1.w_off, G + L1.w_off, 1.f))) return e;
    if ((e = run_conv(b, 1, L1, b->gdy, b->WB + L1.w_off, nullptr, b->gda, 0.f))) return e;
    const float* addsrc = gx;   // identity shortcut
    if (bs.first) {
      ConvLayer& Lp = b->conv[33 + (i == 3 ? 0 : i == 7 ? 1 : 2)];
      if ((e = run_conv(b, 2, Lp, gxb, b->xb[i], G + Lp.w_off, G + Lp.w_off, 1.f))) return e;
      if ((e = run_conv(b, 1, Lp, gxb, b->WB + Lp.w_off, nullptr, gxn, 0.f))) return e;
      addsrc = gxn;
    }
    switch (i) {   // GroupNorm_0 backward + shortcut -> dx_i into the other ping-pong buffer
      case 0: case 1: case 2: gn_bwd<64, 1024, false><<<grid, 512, 0, st>>>(b->gda, b->x[i], b->st1[i], g1, g1 + 64, addsrc, gxn, gxbn, dg1, dg1 + 64); break;
      case 3: gn_bwd<64, 1024, true><<<grid, 512, 0, st>>>(b->gda, b->x[i], b->st1[i], g1, g1 + 64, addsrc, gxn, gxbn, dg1, dg1 + 64); break;
      case 4: case 5: case 6: gn_bwd<128, 256, false><<<grid, 512, 0, st>>>(b->gda, b->x[i], b->st1[i], g1, g1 + 128, addsrc, gxn, gxbn, dg1, dg1 + 128); break;
      case 7: gn_bwd<128, 256, true><<<grid, 512, 0, st>>>(b->gda, b->x[i], b->st1[i], g1, g1 + 128, addsrc, gxn, gxbn, dg1, dg1 + 128); break;
      case 13: gn_bwd<256, 64, true><<<grid, 512, 0, st>>>(b->gda, b->x[i], b->st1[i], g1, g1 + 256, addsrc, gxn, gxbn, dg1, dg1 + 256); break;
      case 14: case 15: gn_bwd<512, 16, false><<<grid, 512, 0, st>>>(b->gda, b->x[i], b->st1[i], g1, g1 + 512, addsrc, gxn, gxbn, dg1, dg1 + 512); break;
      default: gn_bwd<256, 64, false><<<grid, 512, 0, st>>>(b->gda, b->x[i], b->st1[i], g1, g1 + 256, addsrc, gxn, gxbn, dg1, dg1 + 256); break;
    }
    std::swap(gx, gxn); std::swap(gxb, gxbn);
  }
  maxpool_bwd<<<(N * 64 * 64 * 16 + 255) / 256, 256, 0, st>>>(b->parg, gx, b->dc0, N);
  if ((e = run_conv(b, 2, b->conv[0], b->dc0, b->img, G + b->conv[0].w_off, G + b->conv[0].w_off, 1.f))) return e;
  scale_kernel<<<512, 256, 0, st>>>(G, b->n_par, 1.f / b->loss_scale);
  return (int)cudaGetLastError();
}

// Times every compiled CUTLASS kernel (and split-K) per layer and op on the runtime's buffers; keeps the fastest.
static void autotune(BC* b) {
  cudaStream_t st = b->stream;
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  const int splits[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
  for (size_t li = 0; li < b->conv.size(); li++) {
    ConvLayer& L = b->conv[li];
    for (int op = 0; op < 3; op++) {
      if (op == 1 && li == 0) continue;   // the stem has no input gradient
      const ConvKernel* ks = op == 0 ? b->kf : op == 1 ? b->kd : b->kw;
      const int nk = op == 0 ? b->nf : op == 1 ? b->nd : b->nw;
      float best = 1e30f; int bk = -1, bs = 1;
      // any large-enough buffers: the values do not matter for timing
      const void* A = op == 0 ? (li == 0 ? (const void*)b->img : (const void*)b->dc0) : (li == 0 ? (const void*)b->dc0 : (const void*)b->gxb);
      const void* B = op == 2 ? (li == 0 ? (const void*)b->img : (const void*)b->dc0) : (const void*)(b->WB + L.w_off);
      void* D = op == 2 ? (void*)(b->G + L.w_off) : op == 0 ? (void*)b->c0 : out16(L, 1) ? (void*)b->gda : (void*)b->gx;
      for (int k = 0; k < nk; k++) {
        if (ks[k].out16 != (int)out16(L, op)) continue;
        for (int si = 0; si < (op == 2 ? 10 : 3); si++) {
          const int sk = op == 2 ? splits[si] : (si == 0 ? 1 : si == 1 ? 2 : 4);
          if (ks[k].can(L.s, sk) || ks[k].workspace(L.s, sk) > b->ws_bytes) continue;
          if (ks[k].run(L.s, sk, A, B, D, D, 1.f, 0.f, b->ws, st)) { cudaGetLastError(); continue; }
          cudaEventRecord(e0, st);
          for (int r = 0; r < 3; r++) ks[k].run(L.s, sk, A, B, D, D, 1.f, 0.f, b->ws, st);
          cudaEventRecord(e1, st); cudaEventSynchronize(e1);
          float ms; cudaEventElapsedTime(&ms, e0, e1);
          if (cudaGetLastError() != cudaSuccess) continue;
          if (ms < best) { best = ms; bk = k; bs = sk; }
        }
      }
      if (op == 0) { L.kf = bk; L.sf = bs; } else if (op == 1) { L.kd = bk; L.sd = bs; } else { L.kw = bk; L.sw = bs; }
    }
  }
  cudaEventDestroy(e0); cudaEventDestroy(e1);
}

// One-time capture of the whole forward or backward on the runtime's private stream, reading and writing only
// runtime-owned buffers: every call then copies XLA's buffers in and replays the graph on XLA's stream. Each runtime
// API launch costs ~12 us of host time under XLA; ~117 launches per direction become one graph launch.
static cudaGraphExec_t capture(BC* b, bool fwd) {
  cudaStream_t old = b->stream; b->stream = b->cap;
  cudaGraph_t g = nullptr; cudaGraphExec_t ex = nullptr;
  if (cudaStreamBeginCapture(b->cap, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { b->stream = old; return nullptr; }
  const int e = fwd ? forward(b) : backward(b);
  const cudaError_t ce = cudaStreamEndCapture(b->cap, &g);
  b->stream = old;
  if (e || ce != cudaSuccess || !g) { fprintf(stderr, "fast bc: graph capture failed (%d, %s)\n", e, cudaGetErrorString(ce)); return nullptr; }
  if (cudaGraphInstantiate(&ex, g, 0) != cudaSuccess) ex = nullptr;
  cudaGraphDestroy(g);
  return ex;
}

// Leaf descriptors, in the packed order: conv kernels RSCK -> KRSC (stem Cin padded 9 -> 16, the pad stays zero),
// everything else a straight copy. All 106 go by value as one kernel argument (3.4 KB < 4 KB).
static void make_desc(BC* b) {
  int i = 0;
  for (auto& c : b->conv) {
    b->desc.l[i] = {nullptr, c.s.R, c.s.S, i == 0 ? 9 : c.s.C, c.s.C, c.s.K, (int)c.w_off}; i++;
  }
  for (int g = 0; g < 33; g++) {
    const int n = (int)((g + 1 < 33 ? b->gn_off[g + 1] : b->head_w) - b->gn_off[g]) / 2;
    b->desc.l[i++] = {nullptr, 1, 1, n, n, 1, (int)b->gn_off[g]};
    b->desc.l[i++] = {nullptr, 1, 1, n, n, 1, (int)(b->gn_off[g] + n)};
  }
  b->desc.l[i++] = {nullptr, 1, 1, 8192 * 512, 8192 * 512, 1, (int)b->head_w};
  b->desc.l[i++] = {nullptr, 1, 1, 512, 512, 1, (int)b->head_b};
  b->desc.l[i++] = {nullptr, 1, 1, 512, 512, 1, (int)b->ln_g};
  b->desc.l[i++] = {nullptr, 1, 1, 512, 512, 1, (int)b->ln_b};
}
// conv leaves: per (r, s) tap a C x K block (RSCK, k fastest) <-> K x C rows of KRSC, through a 32 x 32 shared tile
// so reads and writes are both coalesced. PACK: leaves -> P (fp32) and WB (fp16); else leaves += G.
template <bool PACK>
__global__ void __launch_bounds__(256) leaves_conv(const Leaves L, int first, float* P, T* WB, const float* G) {
  const Leaf f = L.l[first + blockIdx.z];
  const int RS = f.R * f.S, tap = blockIdx.y; if (tap >= RS) return;
  const int tc = (f.C + 31) / 32, tk = (f.K + 31) / 32; if ((int)blockIdx.x >= tc * tk) return;
  const int c0 = (blockIdx.x % tc) * 32, k0 = (blockIdx.x / tc) * 32;
  __shared__ float tile[32][33];
  const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;   // 32 x 8
  const size_t src = (size_t)tap * f.C * f.K;
  const size_t dst = (size_t)f.off + (size_t)tap * f.Cp;
  if (PACK) {
    for (int y = ty; y < 32; y += 8) { const int c = c0 + y, k = k0 + tx; tile[y][tx] = (c < f.C && k < f.K) ? f.p[src + (size_t)c * f.K + k] : 0.f; }
    __syncthreads();
    for (int y = ty; y < 32; y += 8) {
      const int k = k0 + y, c = c0 + tx;
      if (k < f.K && c < f.C) { const size_t d = dst + (size_t)k * RS * f.Cp + c; const float v = tile[tx][y]; P[d] = v; WB[d] = T(v); }
    }
  } else {
    for (int y = ty; y < 32; y += 8) { const int k = k0 + y, c = c0 + tx; tile[y][tx] = (k < f.K && c < f.C) ? G[dst + (size_t)k * RS * f.Cp + c] : 0.f; }
    __syncthreads();
    float* out = const_cast<float*>(f.p);
    for (int y = ty; y < 32; y += 8) {
      const int c = c0 + y, k = k0 + tx;
      if (c < f.C && k < f.K) { const size_t o = src + (size_t)c * f.K + k; out[o] += tile[tx][y]; }
    }
  }
}
template <bool PACK>
__global__ void leaves_flat(const Leaves L, int first, float* P, T* WB, const float* G) {
  const Leaf f = L.l[first + blockIdx.y]; const size_t n = (size_t)f.C;
  float* out = const_cast<float*>(f.p);
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    if (PACK) { const float v = f.p[i]; P[f.off + i] = v; WB[f.off + i] = T(v); }
    else out[i] += G[f.off + i];
  }
}
template <bool PACK>
static void run_leaves(const Leaves& L, BC* b, cudaStream_t st) {
  leaves_conv<PACK><<<dim3(2, 49, 1), 256, 0, st>>>(L, 0, b->P, b->WB, b->G);     // stem: 49 taps, 9 x 64
  leaves_conv<PACK><<<dim3(256, 9, 35), 256, 0, st>>>(L, 1, b->P, b->WB, b->G);    // 3x3 / 1x1: <= 512 x 512 = 256 tiles
  leaves_flat<PACK><<<dim3(64, kLeaves - 36), 256, 0, st>>>(L, 36, b->P, b->WB, b->G);
}

static BC* g_rt[16][4];
static BC* lookup(const char* opaque, size_t len) {
  char buf[32]; size_t n = len < 31 ? len : 31; memcpy(buf, opaque, n); buf[n] = 0;
  const int N = atoi(buf); int dev = 0; cudaGetDevice(&dev);
  for (int i = 0; i < 4; i++) if (g_rt[dev][i] && g_rt[dev][i]->N == N) return g_rt[dev][i];
  fprintf(stderr, "fast bc: no runtime for device %d N %d\n", dev, N); return nullptr;
}

extern "C" {

// The runtime for N rows on device `dev`, autotuned; 0 on success.
int bc_create(int dev, int N, float loss_scale) {
  CK(cudaSetDevice(dev));
  BC* b = new BC();
  b->N = N; b->loss_scale = loss_scale;
  b->nf = bc_fprop_kernels(&b->kf); b->nd = bc_dgrad_kernels(&b->kd); b->nw = bc_wgrad_kernels(&b->kw);
  size_t off = 0;
  auto add = [&](ConvShape s, int f16, int d16) {
    ConvLayer L; L.s = s; L.w_off = off; L.f16 = f16; L.d16 = d16; off += (size_t)s.K * s.R * s.S * s.C; b->conv.push_back(L); };
  add({N, 133, 133, 16, 64, 7, 7, 64, 64, 0, 2}, 1, 0);   // stem -> c0 (maxpool input)
  for (int i = 0; i < 16; i++) {
    const BlockShape bs = block_shape(i);
    const int hp = bs.s == 2 ? bs.hi + 1 : bs.hi;
    add({N, hp, hp, bs.cin, bs.cout, 3, 3, bs.ho, bs.ho, bs.s == 1 ? 1 : 0, bs.s}, 1, 1);   // Conv_0 -> y1
    add({N, bs.ho, bs.ho, bs.cout, bs.cout, 3, 3, bs.ho, bs.ho, 1, 1}, 1, 1);              // Conv_1 (+ shortcut) -> x
  }
  for (int i : {3, 7, 13}) { const BlockShape bs = block_shape(i); add({N, bs.hi, bs.hi, bs.cin, bs.cout, 1, 1, bs.ho, bs.ho, 0, 2}, 1, 0); }
  for (int i = 0; i < 33; i++) {
    const int c = i == 32 ? 512 : (i % 2 == 0 ? block_shape(i / 2).cin : block_shape(i / 2).cout);
    b->gn_off[i] = off; off += 2 * c;
  }
  b->head_w = off; off += 8192 * 512; b->head_b = off; off += 512; b->ln_g = off; off += 512; b->ln_b = off; off += 512;
  b->n_par = off;
  auto al = [](auto** p, size_t bytes) { CK(cudaMalloc((void**)p, bytes)); return 0; };
  size_t gmax = (size_t)N * 32 * 32 * 64;
  if (al(&b->P, off * 4) || al(&b->G, off * 4) || al(&b->WB, off * 2) || al(&b->img, (size_t)N * 133 * 133 * 16 * 2) ||
      al(&b->jmean, N * 3 * 4) || al(&b->c0, (size_t)N * 64 * 64 * 64 * 2) || al(&b->parg, (size_t)N * 32 * 32 * 64) ||
      al(&b->dc0, (size_t)N * 64 * 64 * 64 * 2)) return 1;
  for (int i = 0; i <= 16; i++) {
    const int c = i == 16 ? 512 : block_shape(i).cin, h = i == 16 ? 4 : block_shape(i).hi;
    if (al(&b->x[i], (size_t)N * h * h * c * 2)) return 1;
  }
  for (int i = 0; i < 16; i++) {
    const BlockShape bs = block_shape(i);
    const int hp = bs.s == 2 ? bs.hi + 1 : bs.hi;
    if (al(&b->a1[i], (size_t)N * hp * hp * bs.cin * 2) || al(&b->y1[i], (size_t)N * bs.ho * bs.ho * bs.cout * 2) ||
        al(&b->a2[i], (size_t)N * bs.ho * bs.ho * bs.cout * 2) || al(&b->st1[i], N * 4 * 8) || al(&b->st2[i], N * 4 * 8)) return 1;
    if (bs.s == 2) CK(cudaMemset(b->a1[i], 0, (size_t)N * hp * hp * bs.cin * 2));   // the pad row/col stays zero
    b->xb[i] = b->r[i] = nullptr;
    if (bs.first && (al(&b->xb[i], (size_t)N * bs.hi * bs.hi * bs.cin * 2) || al(&b->r[i], (size_t)N * bs.ho * bs.ho * bs.cout * 2))) return 1;
    gmax = std::max(gmax, (size_t)N * hp * hp * bs.cin);
  }
  if (al(&b->ah, (size_t)N * 8192 * 2) || al(&b->sth, N * 4 * 8) || al(&b->dpre, N * 512 * 4) || al(&b->z, N * 512 * 4) ||
      al(&b->gx, gmax * 4) || al(&b->gxb, gmax * 2) || al(&b->gx2, gmax * 4) || al(&b->gxb2, gmax * 2) ||
      al(&b->gda, gmax * 2) || al(&b->gdy, gmax * 2) || al(&b->gdah, (size_t)N * 8192 * 4) || al(&b->gddb, N * 512 * 2) ||
      al(&b->img_in, (size_t)N * 128 * 128 * 9) || al(&b->jf_in, (size_t)N * 12 * 4) || al(&b->dz_in, (size_t)N * 512 * 4)) return 1;
  b->ws_bytes = 64 << 20;
  if (al(&b->ws, b->ws_bytes)) return 1;
  CK(cudaMemset(b->img, 0, (size_t)N * 133 * 133 * 16 * 2));
  CK(cudaMemset(b->P, 0, off * 4)); CK(cudaMemset(b->G, 0, off * 4)); CK(cudaMemset(b->WB, 0, off * 2));
  CK(cudaStreamCreateWithFlags(&b->stream, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithFlags(&b->cap, cudaStreamNonBlocking));
  make_desc(b);
  autotune(b);
  for (auto& L : b->conv) if (L.kf < 0 || L.kw < 0 || (L.kd < 0 && &L != &b->conv[0])) { fprintf(stderr, "fast bc: no conv kernel\n"); return 2; }
  CK(cudaStreamSynchronize(b->stream));
  for (int i = 0; i < 4; i++) if (!g_rt[dev][i]) { g_rt[dev][i] = b; return 0; }
  return 3;
}

// buffers = {106 leaves, uint8 images (N,128,128,9), jitter factors (N,3,4), z out (N,512)}
void bc_fwd(cudaStream_t stream, void** buffers, const char* opaque, size_t len, void* status) {
  BC* b = lookup(opaque, len); if (!b) return;
  if (!b->gfwd) b->gfwd = capture(b, true);
  Leaves L = b->desc;
  for (int i = 0; i < kLeaves; i++) L.l[i].p = (const float*)buffers[i];
  run_leaves<true>(L, b, stream);
  cudaMemcpyAsync(b->img_in, buffers[kLeaves], (size_t)b->N * 128 * 128 * 9, cudaMemcpyDeviceToDevice, stream);
  cudaMemcpyAsync(b->jf_in, buffers[kLeaves + 1], (size_t)b->N * 12 * 4, cudaMemcpyDeviceToDevice, stream);
  cudaGraphLaunch(b->gfwd, stream);
  cudaMemcpyAsync(buffers[kLeaves + 2], b->z, (size_t)b->N * 512 * 4, cudaMemcpyDeviceToDevice, stream);
}
// buffers = {dz (N,512), 106 running sums (aliased to the outputs), 106 outputs}: out_i = sum_i + dL/dleaf_i
void bc_bwd(cudaStream_t stream, void** buffers, const char* opaque, size_t len, void* status) {
  BC* b = lookup(opaque, len); if (!b) return;
  if (!b->gbwd) b->gbwd = capture(b, false);
  cudaMemcpyAsync(b->dz_in, buffers[0], (size_t)b->N * 512 * 4, cudaMemcpyDeviceToDevice, stream);
  cudaGraphLaunch(b->gbwd, stream);
  Leaves L = b->desc;
  for (int i = 0; i < kLeaves; i++) {
    float* out = (float*)buffers[1 + kLeaves + i]; const float* in = (const float*)buffers[1 + i];
    if (out != in) cudaMemcpyAsync(out, in, (size_t)L.l[i].R * L.l[i].S * L.l[i].C * L.l[i].K * 4, cudaMemcpyDeviceToDevice, stream);
    L.l[i].p = out;
  }
  run_leaves<false>(L, b, stream);
}

// dst[i] <- src[i] (row_bytes each) on `threads` host threads; ctypes releases the GIL for the call, so inference
// requests are not held up by a batch draw
int bc_gather_rows(const uint64_t* dst, const uint64_t* src, int64_t n, int64_t row_bytes, int threads) {
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; t++)
    pool.emplace_back([=] { for (int64_t i = t; i < n; i += threads) memcpy((void*)dst[i], (const void*)src[i], (size_t)row_bytes); });
  for (auto& th : pool) th.join();
  return 0;
}
}
