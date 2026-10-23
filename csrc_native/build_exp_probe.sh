#!/bin/bash
# Build the exp-path probe as a torch extension (host: g++, device+link: mxcc).
# Usage: bash build_exp_probe.sh <variant 0..3>
set -x
export MACA_PATH=/opt/maca
VARIANT=${1:-0}
ROOT=${MXFLASHATTN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
SRC=$ROOT/csrc_native
TORCH=/opt/conda/lib/python3.10/site-packages/torch
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
cd "$SRC" || exit 1

"$MXCC" -x maca -offload-arch native -fPIC -O2 -std=c++17 -DEXPV=$VARIANT \
  -c exp_probe.cu -o exp_probe.o
RC1=$?
"$MXCC" -fPIC -O2 -std=c++17 -c exp_probe_binding.cpp -o exp_probe_binding.o \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" -I/opt/conda/include/python3.10 \
  -DTORCH_EXTENSION_NAME=mxexpprobe -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100
RC2=$?
if [ $RC1 -ne 0 ] || [ $RC2 -ne 0 ]; then echo "COMPILE_FAIL rc=$RC1/$RC2"; exit 1; fi

"$MXCC" -shared -fPIC exp_probe.o exp_probe_binding.o \
  -L"$TORCH/lib" -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python -o mxexpprobe.so
RC3=$?
if [ $RC3 -ne 0 ]; then
  echo "SIMPLE_LINK_FAIL, retry with maca-link flags"
  "$MXCC" -shared -fPIC -DNV_ARCH_A100 -Xdevice -D__CUDA_ARCH__=800 \
    -forward-unknown-to-compiler -D__XCORE_WN__ -fgpu-rdc --maca-link \
    -lToolsExt_cu -lruntime_cu -lmcToolsExt \
    exp_probe.o exp_probe_binding.o -L"$TORCH/lib" -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python \
    -o mxexpprobe.so
  RC3=$?
fi
ls -la mxexpprobe.so 2>/dev/null
echo "BUILD_RC=$RC3"
