#!/usr/bin/env bash
# Learner process (on the GPU machine): bash scripts/learner.sh METHOD --run DIR [...] < tokenfile
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster.env
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
# allocate GPU memory on demand: inference and two-GPU BC share GPU0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# large batch buffers from the heap, never returned to the OS: no page-fault stalls on every 140 MB batch
export MALLOC_MMAP_THRESHOLD_=4294967296 MALLOC_TRIM_THRESHOLD_=68719476736 MALLOC_TOP_PAD_=1073741824
eval "${LEARNER_SETUP:-}"
read -r LI_TOKEN || [[ -n $LI_TOKEN ]]
export LI_TOKEN
exec "$LEARNER_PYTHON" -m "learner.$1" "${@:2}"
