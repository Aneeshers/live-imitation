#!/usr/bin/env bash
# Build the CUDA kernels of learner/live_imitation.py on the GPU machine (CUDA 12, sm_86), about 2 minutes:
#   bash learner/fast/build.sh [CHUNK EXECUTE]      the inference kernel is compiled for one chunk shape (default 5 4)
# -> learner/fast/build/libbc.so (BC encoder) and build/libinfer_h<CHUNK>e<EXECUTE>.so (robot inference).
# CUTLASS_DIR: a CUTLASS checkout (default: cloned into learner/fast/third_party at the tested commit). NVCC, ARCH.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
H=${1:-5} E=${2:-4}
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
ARCH=${ARCH:-sm_86}
CUTLASS_DIR=${CUTLASS_DIR:-$here/third_party/cutlass}
if [[ ! -f $CUTLASS_DIR/include/cutlass/cutlass.h ]]; then
    git clone -q https://github.com/NVIDIA/cutlass "$CUTLASS_DIR"
    git -C "$CUTLASS_DIR" checkout -q b2f249acd20392beeb16f5e5a31f4f1a4e38b3bd
fi
out=$here/build; mkdir -p "$out"
nv=("$NVCC" -O3 -std=c++17 -arch=$ARCH -lineinfo -I"$CUTLASS_DIR/include" -I"$here/csrc" -Xcompiler -fPIC)
compile() {   # log file, nvcc arguments...
    local log=$1; shift
    "${nv[@]}" "$@" > "$log" 2>&1 || { echo "FAILED: $*" >&2; grep -m10 -A3 error "$log" >&2; return 1; }
}
pids=()
for op in 0 1 2; do   # the three CUTLASS convolution sets dominate compile time
    compile "$out/conv$op.log" -DCONV_OP=$op -c "$here/csrc/bc_conv.cu" -o "$out/conv$op.o" & pids+=($!)
done
compile "$out/bc.log" -c "$here/csrc/bc.cu" -o "$out/bc.o" & pids+=($!)
compile "$out/infer.log" -DFB_H=$H -DFB_E=$E -shared "$here/csrc/infer.cu" -o "$out/libinfer_h${H}e${E}.so" & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done
"${nv[@]}" -shared -o "$out/libbc.so" "$out/bc.o" "$out/conv0.o" "$out/conv1.o" "$out/conv2.o"
echo "built $out/libbc.so $out/libinfer_h${H}e${E}.so"
