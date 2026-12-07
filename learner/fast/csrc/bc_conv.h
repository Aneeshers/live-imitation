// Type-erased CUTLASS 2.x implicit-GEMM convolutions (Sm80 tensor ops, fp16 NHWC operands, fp32 accumulation, fp32 or
// fp16 NHWC output D = alpha * conv + beta * C). fprop, dgrad and wgrad are separate translation units so they compile
// in parallel; bc.cu times every kernel per layer at startup and keeps the fastest.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

struct ConvShape {   // one cross-correlation, NHWC activations, KRSC filter
  int N, H, W, C, K, R, S, P, Q, pad, stride;
};

struct ConvKernel {
  const char* name;
  int out16;   // D (and C) element: 0 fp32, 1 fp16
  int (*can)(const ConvShape&, int splitk);   // 0 if supported
  size_t (*workspace)(const ConvShape&, int splitk);
  // CUTLASS operand convention: fprop (x, w) -> y; dgrad (dy, w) -> dx; wgrad (dy, x) -> dw. C may alias D.
  int (*run)(const ConvShape&, int splitk, const void* A, const void* B, const void* C, void* D, float alpha,
             float beta, void* ws, cudaStream_t);
};

extern "C" {
int bc_fprop_kernels(const ConvKernel** out);
int bc_dgrad_kernels(const ConvKernel** out);
int bc_wgrad_kernels(const ConvKernel** out);
}
