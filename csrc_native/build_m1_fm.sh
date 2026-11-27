#!/bin/bash
# Build the M1 kernel with MetaX fast-math enabled.
#
# Why: the dependent-exponent probe showed that __builtin_exp2f lowers to an
# inlined *software* libdevice expansion on C500, not to the hardware
# ex2.approx instruction.  The dot-product+shuffle decode path needs one
# exponent per (token, query head) *per lane* (16 lanes redundantly exponentiate
# the same reduced score), so it burns 8x more exponents per KV token than the
# MMA path.  Without fast math that redundancy is exposed as a hard compute
# ceiling; with it the exponents become one instruction each.
#
# Usage: bash build_m1_fm.sh [exp_mode]
set -x
export MACA_PATH=/opt/maca
EXPMODE=${1:-1}
GQEXTRA=${2:-0}
SRC=${MXFLASHATTN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/csrc_native
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
PYTHON=${PYTHON:-/opt/conda/bin/python}
TORCH_CFLAGS=$("$PYTHON" -c 'from torch.utils.cpp_extension import include_paths; print(" ".join("-I" + p for p in include_paths()))') || exit 1
TORCH_LIB=$("$PYTHON" -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))') || exit 1
PY_INCLUDE=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))') || exit 1
cd "$SRC" || exit 1
rm -f m1_kernel_fm.o m1_binding_fm.o mxmmain_fm.so
"$MXCC" -x maca -offload-arch native -fPIC -O3 -std=c++17 -use-fast-math \
  -DMXFA_EXP_MODE=$EXPMODE -DMXFA_GQ_EXTRA=$GQEXTRA \
  -c m1_kernel.cpp -o m1_kernel_fm.o 2>&1 | tee /tmp/m1fm_k.log | grep -iE "error" | head -12
RC1=${PIPESTATUS[0]}
[ "$RC1" -ne 0 ] && { echo KERNEL_COMPILE_FAIL RC=$RC1; exit 1; }
"$MXCC" -fPIC -O2 -std=c++17 -c m1_binding.cpp -o m1_binding_fm.o \
  $TORCH_CFLAGS -I"$PY_INCLUDE" \
  -DTORCH_EXTENSION_NAME=mxmmain -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 2>&1 | tee /tmp/m1fm_b.log | grep -iE "error" | head -12
RC2=${PIPESTATUS[0]}
[ "$RC2" -ne 0 ] && { echo BINDING_COMPILE_FAIL RC=$RC2; exit 1; }
"$MXCC" -shared -fPIC m1_kernel_fm.o m1_binding_fm.o \
  -L"$TORCH_LIB" -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python -o mxmmain_fm.so 2>&1 | grep -iE "error" | head -12
RC3=${PIPESTATUS[0]}
[ "$RC3" -ne 0 ] && { echo LINK_FAIL RC=$RC3; exit 1; }
ls -la mxmmain_fm.so
cp -f mxmmain_fm.so "mxmmain_fm_exp${EXPMODE}_gq${GQEXTRA}.so"
echo "M1_FM_BUILD_OK exp_mode=$EXPMODE gq_extra=$GQEXTRA"
