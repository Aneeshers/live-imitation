// CUTLASS convolution instantiations; compile with -DCONV_OP=0 (fprop), 1 (dgrad) or 2 (wgrad).
#include "bc_conv.h"
#include "cutlass/cutlass.h"
#include "cutlass/conv/conv2d_problem_size.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/conv/kernel/default_conv2d_dgrad.h"
#include "cutlass/conv/kernel/default_conv2d_wgrad.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/conv/threadblock/threadblock_swizzle.h"
#include <type_traits>

using Elem = cutlass::half_t;
using Layout = cutlass::layout::TensorNHWC;
using Inst = cutlass::gemm::GemmShape<16, 8, 16>;

static cutlass::conv::Conv2dProblemSize problem(const ConvShape& s, int splitk) {
  return cutlass::conv::Conv2dProblemSize(s.N, s.H, s.W, s.C, s.K, s.R, s.S, s.P, s.Q, s.pad, s.pad, s.stride, s.stride,
                                          1, 1, cutlass::conv::Mode::kCrossCorrelation, splitk, 1);
}

template <int OP, int TM, int TN, int TK, int WM, int WN, int ST, cutlass::conv::IteratorAlgorithm ALG,
          cutlass::conv::StrideSupport SS, typename Out = float>
struct Op {
  // the epilogue converts the fp32 accumulator to Out: fp16 for tensors that only GroupNorm / maxpool read
  using Epi = cutlass::epilogue::thread::LinearCombination<Out, 128 / cutlass::sizeof_bits<Out>::value, float, float>;
  using TB = cutlass::gemm::GemmShape<TM, TN, TK>;
  using WP = cutlass::gemm::GemmShape<WM, WN, TK>;
  using Swz = std::conditional_t<OP == 1 && SS == cutlass::conv::StrideSupport::kStrided,
                                 cutlass::conv::threadblock::StridedDgradIdentityThreadblockSwizzle<1>,
                                 cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>>;
  template <int O, int Dummy = 0> struct Sel;
  template <int Dummy> struct Sel<0, Dummy> {
    using K = typename cutlass::conv::kernel::DefaultConv2dFprop<Elem, Layout, Elem, Layout, Out, Layout, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WP, Inst, Epi, Swz, ST, cutlass::arch::OpMultiplyAdd,
        ALG, SS>::Kernel;
  };
  template <int Dummy> struct Sel<1, Dummy> {
    using K = typename cutlass::conv::kernel::DefaultConv2dDgrad<Elem, Layout, Elem, Layout, Out, Layout, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WP, Inst, Epi, Swz, ST, cutlass::arch::OpMultiplyAdd,
        ALG, SS>::Kernel;
  };
  template <int Dummy> struct Sel<2, Dummy> {
    using K = typename cutlass::conv::kernel::DefaultConv2dWgrad<Elem, Layout, Elem, Layout, Out, Layout, float,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WP, Inst, Epi, Swz, ST, cutlass::arch::OpMultiplyAdd,
        ALG>::Kernel;
  };
  using Dev = cutlass::conv::device::ImplicitGemmConvolution<typename Sel<OP>::K>;
  static constexpr cutlass::conv::Operator kOp = Dev::kConvolutionalOperator;

  static typename Dev::Arguments args(const ConvShape& s, int splitk, const void* A, const void* B, const void* C,
                                      void* D, float alpha, float beta) {
    auto p = problem(s, splitk);
    auto ea = cutlass::conv::implicit_gemm_tensor_a_extent(kOp, p);
    auto eb = cutlass::conv::implicit_gemm_tensor_b_extent(kOp, p);
    auto ec = cutlass::conv::implicit_gemm_tensor_c_extent(kOp, p);
    cutlass::TensorRef<Elem, Layout> ra((Elem*)A, Layout::packed(ea));
    cutlass::TensorRef<Elem, Layout> rb((Elem*)B, Layout::packed(eb));
    cutlass::TensorRef<Out, Layout> rc((Out*)C, Layout::packed(ec));
    cutlass::TensorRef<Out, Layout> rd((Out*)D, Layout::packed(ec));
    return typename Dev::Arguments(p, ra, rb, rc, rd, {alpha, beta}, cutlass::conv::SplitKMode::kSerial);
  }
  static int can(const ConvShape& s, int splitk) {
    auto a = args(s, splitk, nullptr, nullptr, nullptr, nullptr, 1.f, 0.f);
    return Dev::can_implement(a) == cutlass::Status::kSuccess ? 0 : 1;
  }
  static size_t workspace(const ConvShape& s, int splitk) {
    auto a = args(s, splitk, nullptr, nullptr, nullptr, nullptr, 1.f, 0.f);
    return Dev::get_workspace_size(a);
  }
  static int run(const ConvShape& s, int splitk, const void* A, const void* B, const void* C, void* D, float alpha,
                 float beta, void* ws, cudaStream_t st) {
    Dev op;
    auto a = args(s, splitk, A, B, C, D, alpha, beta);
    if (op.initialize(a, ws, st) != cutlass::Status::kSuccess) return 2;
    return op(st) == cutlass::Status::kSuccess ? 0 : 3;
  }
};

#define OPT cutlass::conv::IteratorAlgorithm::kOptimized
#define ANA cutlass::conv::IteratorAlgorithm::kAnalytic
#define UNI cutlass::conv::StrideSupport::kUnity
#define STR cutlass::conv::StrideSupport::kStrided
#define KO_(OPN, TM, TN, TK, WM, WN, ST, ALG, SS, OUT, O16, NAME)                                                \
  {NAME, O16, &Op<OPN, TM, TN, TK, WM, WN, ST, ALG, SS, OUT>::can, &Op<OPN, TM, TN, TK, WM, WN, ST, ALG, SS, OUT>::workspace, \
   &Op<OPN, TM, TN, TK, WM, WN, ST, ALG, SS, OUT>::run}
#define K_(OPN, TM, TN, TK, WM, WN, ST, ALG, SS, NAME) KO_(OPN, TM, TN, TK, WM, WN, ST, ALG, SS, float, 0, NAME)
// fprop/dgrad configs also built with an fp16 output (name suffix _h)
#define KH_(OPN, TM, TN, TK, WM, WN, ST, ALG, SS, NAME) K_(OPN, TM, TN, TK, WM, WN, ST, ALG, SS, NAME), \
  KO_(OPN, TM, TN, TK, WM, WN, ST, ALG, SS, Elem, 1, NAME "_h")

#if CONV_OP == 0
static const ConvKernel kKernels[] = {
    KH_(0, 128, 128, 32, 64, 64, 3, OPT, STR, "fprop_128x128x32_s3"),
    KH_(0, 128, 128, 32, 64, 64, 4, OPT, STR, "fprop_128x128x32_s4"),
    KH_(0, 256, 128, 32, 64, 64, 3, OPT, STR, "fprop_256x128x32_s3"),
    KH_(0, 128, 256, 32, 64, 64, 3, OPT, STR, "fprop_128x256x32_s3"),
    KH_(0, 128, 64, 32, 64, 32, 4, OPT, STR, "fprop_128x64x32_s4"),
    KH_(0, 64, 128, 32, 32, 64, 4, OPT, STR, "fprop_64x128x32_s4"),
    KH_(0, 64, 64, 32, 32, 32, 5, OPT, STR, "fprop_64x64x32_s5"),
    KH_(0, 128, 128, 64, 64, 64, 3, OPT, STR, "fprop_128x128x64_s3"),
    KH_(0, 128, 64, 32, 64, 32, 4, ANA, STR, "fprop_128x64x32_s4_analytic"),
};
extern "C" int bc_fprop_kernels(const ConvKernel** out) { *out = kKernels; return sizeof(kKernels) / sizeof(kKernels[0]); }
#elif CONV_OP == 1
static const ConvKernel kKernels[] = {
    KH_(1, 128, 128, 32, 64, 64, 3, OPT, UNI, "dgrad_128x128x32_s3"),
    KH_(1, 128, 128, 32, 64, 64, 4, OPT, UNI, "dgrad_128x128x32_s4"),
    KH_(1, 256, 128, 32, 64, 64, 3, OPT, UNI, "dgrad_256x128x32_s3"),
    KH_(1, 128, 64, 32, 64, 32, 4, OPT, UNI, "dgrad_128x64x32_s4"),
    KH_(1, 64, 128, 32, 32, 64, 4, OPT, UNI, "dgrad_64x128x32_s4"),
    KH_(1, 64, 64, 32, 32, 32, 5, OPT, UNI, "dgrad_64x64x32_s5"),
    KH_(1, 128, 128, 32, 64, 64, 3, OPT, STR, "dgrad_strided_128x128x32_s3"),
    KH_(1, 128, 64, 32, 64, 32, 4, OPT, STR, "dgrad_strided_128x64x32_s4"),
    KH_(1, 64, 64, 32, 32, 32, 5, OPT, STR, "dgrad_strided_64x64x32_s5"),
    KH_(1, 128, 64, 32, 64, 32, 4, ANA, STR, "dgrad_strided_128x64x32_s4_analytic"),
};
extern "C" int bc_dgrad_kernels(const ConvKernel** out) { *out = kKernels; return sizeof(kKernels) / sizeof(kKernels[0]); }
#else
static const ConvKernel kKernels[] = {
    K_(2, 128, 128, 32, 64, 64, 3, OPT, STR, "wgrad_128x128x32_s3"),
    K_(2, 128, 128, 32, 64, 64, 4, OPT, STR, "wgrad_128x128x32_s4"),
    K_(2, 128, 64, 32, 64, 32, 4, OPT, STR, "wgrad_128x64x32_s4"),
    K_(2, 64, 128, 32, 32, 64, 4, OPT, STR, "wgrad_64x128x32_s4"),
    K_(2, 64, 64, 32, 32, 32, 5, OPT, STR, "wgrad_64x64x32_s5"),
    K_(2, 128, 128, 64, 64, 64, 3, OPT, STR, "wgrad_128x128x64_s3"),
    K_(2, 128, 64, 32, 64, 32, 4, ANA, STR, "wgrad_128x64x32_s4_analytic"),
    // wide-M / narrow-N: less split-K overhead in the late-stage weight gradients
    K_(2, 256, 64, 32, 64, 32, 3, OPT, STR, "wgrad_256x64x32_s3"),
};
extern "C" int bc_wgrad_kernels(const ConvKernel** out) { *out = kKernels; return sizeof(kKernels) / sizeof(kKernels[0]); }
#endif
