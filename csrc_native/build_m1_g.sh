#!/bin/bash
# Generic M1 build with extra flags and a matching python module name.
#
#   build_m1_g.sh <suffix> [extra -D flags...]
#
# Produces mxmmain<suffix>.so whose PyInit symbol matches the file stem, so the
# benchmark can load it directly (torch's importlib looks up PyInit_<stem>).
set -x
export MACA_PATH=/opt/maca
SUFFIX=${1:-}
if (( $# > 0 )); then shift; fi
EXTRA_ARGS=("$@")
EXPMODE=${MXFA_EXP_MODE:-1}
GQEXTRA=${MXFA_GQ_EXTRA:-0}
SRC=${MXFLASHATTN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/csrc_native
MXCC=/opt/maca/mxgpu_llvm/bin/mxcc
PYTHON=${PYTHON:-/opt/conda/bin/python}
TORCH_CFLAGS=$("$PYTHON" -c 'from torch.utils.cpp_extension import include_paths; print(" ".join("-I" + p for p in include_paths()))') || exit 1
TORCH_LIB=$("$PYTHON" -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib"))') || exit 1
PY_INCLUDE=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))') || exit 1
cd "$SRC" || exit 1
OUT="mxmmain${SUFFIX}.so"
KOBJ="m1_kernel${SUFFIX}.o"
BOBJ="m1_binding${SUFFIX}.o"
MOD="mxmmain${SUFFIX}"
rm -f "$OUT" "$KOBJ" "$BOBJ"
"$MXCC" -x maca -offload-arch native -fPIC -O3 -std=c++17 \
  "${EXTRA_ARGS[@]}" -DMXFA_EXP_MODE=$EXPMODE -DMXFA_GQ_EXTRA=$GQEXTRA \
  -c m1_kernel.cpp -o "$KOBJ" 2>&1 | grep -iE "error" | head -12
RC1=${PIPESTATUS[0]}
[ "$RC1" -ne 0 ] && { echo KERNEL_COMPILE_FAIL RC=$RC1; exit 1; }
"$MXCC" -fPIC -O2 -std=c++17 -c m1_binding.cpp -o "$BOBJ" \
  $TORCH_CFLAGS -I"$PY_INCLUDE" \
  -DTORCH_EXTENSION_NAME=$MOD -DTORCH_API_INCLUDE_EXTENSION_H -DUSE_MACA -DNV_ARCH_A100 2>&1 | grep -iE "error" | head -12
RC2=${PIPESTATUS[0]}
[ "$RC2" -ne 0 ] && { echo BINDING_COMPILE_FAIL RC=$RC2; exit 1; }
"$MXCC" -shared -fPIC "$KOBJ" "$BOBJ" \
  -L"$TORCH_LIB" -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_python -o "$OUT" 2>&1 | grep -iE "error" | head -12
RC3=${PIPESTATUS[0]}
[ "$RC3" -ne 0 ] && { echo LINK_FAIL RC=$RC3; exit 1; }
ls -la "$OUT"
echo "M1_BUILD_OK so=$OUT extra=${EXTRA_ARGS[*]}"
