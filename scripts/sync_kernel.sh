#!/bin/sh
# The development copy of the kernel (inkling-rocm/kernels/relpos_fa.cuh, tested standalone) is the single source of
# truth; this copies it into the llama.cpp tree where ggml-cuda/fattn-relpos.cu includes it.
cd "$(dirname "$0")/../.." && cp inkling-rocm/kernels/relpos_fa.cuh ext/llama.cpp/ggml/src/ggml-cuda/fattn-relpos.cuh && echo synced
