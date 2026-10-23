#!/bin/bash
set -x
export MACA_PATH=/opt/maca
SRC=${MXFLASHATTN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/csrc_native
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
PYTHON=${PYTHON:-python}
TORCH_CFLAGS=$("$PYTHON" -c 'from torch.utils.cpp_extension import include_paths; print(" ".join("-I" + p for p in include_paths()))') || exit 1
TORCH_LIB=$("$PYTHON" -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))') || exit 1
PY_INCLUDE=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))') || exit 1
cd "$SRC" || exit 1
rm -f m1_kernel.o m1_binding.o mxmmain.so
EXPMODE=${1:-0}
GQEXTRA=${2:-0}
"$MXCC" -x maca -offload-arch native -fPIC -O3 -std=c++17 -DMXFA_EXP_MODE=$EXPMODE -DMXFA_GQ_EXTRA=$GQEXTRA -c m1_kernel.cpp -o m1_kernel.o 2>&1 | tee /tmp/m1_k.log | grep -iE "error|warning" | head -12
RC1=${PIPESTATUS[0]}
[ "$RC1" -ne 0 ] && { echo KERNEL_COMPILE_FAIL RC=$RC1; exit 1; }
"$MXCC" -fPIC -O2 -std=c++17 -c m1_binding.cpp -o m1_binding.o \
  $TORCH_CFLAGS -I"$PY_INCLUDE" \
  -DTORCH_EXTENSION_NAME=mxmmain -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 2>&1 | tee /tmp/m1_b.log | grep -iE "error|warning" | head -12
RC2=${PIPESTATUS[0]}
[ "$RC2" -ne 0 ] && { echo BINDING_COMPILE_FAIL RC=$RC2; exit 1; }
"$MXCC" -shared -fPIC m1_kernel.o m1_binding.o \
  -L"$TORCH_LIB" -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python -o mxmmain.so 2>&1 | grep -iE "error|warning" | head -12
RC3=${PIPESTATUS[0]}
[ "$RC3" -ne 0 ] && { echo LINK_FAIL RC=$RC3; exit 1; }
ls -la mxmmain.so
cp -f mxmmain.so mxmmain_exp${EXPMODE}_gq${GQEXTRA}.so
echo "M1_BUILD_OK exp_mode=$EXPMODE gq_extra=$GQEXTRA"
