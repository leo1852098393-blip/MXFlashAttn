#!/usr/bin/env bash
# =============================================================================
# MXFlashAttn v1.6 ceiling probe - remote session driver
#
# Runs on the C500 instance.  Uploads are expected to have already placed the
# repository tree and the frozen shared objects under $WORKDIR.
#
# The driver is intentionally restartable: every sweep is resumable, and a
# crash or a stopped instance can be continued with the same command line.
#
# It never prints credentials and never writes the password to disk.
#
#   usage:  bash run_v16_ceiling_session.sh [variant ...]
#           bash run_v16_ceiling_session.sh w3_hd128 w4_hd128
#
# default variant list is the mandatory tier; see the session README.
# =============================================================================
set -u
set -o pipefail

WORKDIR="${WORKDIR:-/root/mxfa_ceiling_20261126}"
LOGDIR="$WORKDIR/logs"
ART="$WORKDIR/artifacts/v16_ceiling_20261126"
REPO="$WORKDIR/repo"
TIMEOUT="${TIMEOUT:-1800}"

# -----------------------------------------------------------------------------
# Environment
#
# A non-interactive SSH session does not read /root/.bashrc, so the MetaX
# environment that the image ships with is not on PATH.  Without it the
# benchmark cannot import torch, vllm_metax or triton at all.  The settings
# below mirror the ones the image puts in /root/.bashrc, and they are set
# here rather than sourced from it so that the session behaves the same no
# matter how it was started.
# -----------------------------------------------------------------------------
MACA_HOME="${MACA_HOME:-/opt/maca}"
export MACA_HOME
export MACA_PATH="$MACA_HOME"
export MACA_CLANG_PATH="${MACA_CLANG_PATH:-$MACA_HOME/mxgpu_llvm/bin}"
export LD_LIBRARY_PATH="$MACA_HOME/lib:$MACA_HOME/ompi/lib:$MACA_HOME/ucx/lib:/opt/mxdriver/lib:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="/opt/mxdriver/lib:${LIBRARY_PATH:-}"
export PATH="/opt/conda/bin:/opt/conda/condabin:$MACA_HOME/mxgpu_llvm/bin:$MACA_HOME/ompi/bin:$MACA_HOME/ucx/bin:/opt/mxdriver/bin:$PATH"

PYTHON="${PYTHON:-/opt/conda/bin/python}"
if [ ! -x "$PYTHON" ]; then
  PYTHON="$(command -v python3 || command -v python || true)"
fi
export PYTHON

# How many logical shapes one child process owns.
#
# Phase 0 measured a fixed ~22 s per child process for the torch + vllm_metax
# import and the CUDA initialisation, independent of the shape size, while the
# measured GPU time of all 70 shapes together was only ~21 s.  Splitting the
# sweep into one shape per child therefore spends nearly all of the rented
# instance time on process startup.  "gq" measures exactly the same 70 shapes
# with two child processes per variant.  Set GROUP_MODE=shape to reproduce the
# Phase 0 process layout instead.
GROUP_MODE="${GROUP_MODE:-gq}"

# Frozen candidate identities.  A mismatch is a hard stop: the sweep must not
# run against a binary whose bytes we cannot account for.
declare -A FROZEN_SHA=(
  [mxmmadec_w3sbwbnh.so]="6af2d6fb9cfd3e39a8b15162e7ad6e949037edeb05601e39d7c2909af395b736"
  [mxmmadec_w4sbwbnh.so]="09434a00da1d2f7e42d595055a2c01f9b7548a2849cbd43129f5be0b941c47fa"
  [mxmmadec_w2sbwbnh.so]="c88999528d652332f9019e00a7db809a3605bb797179b56633fd0331181c4968"
)

DEFAULT_VARIANTS="w3_hd128 w4_hd128 w3_hd64 w4_hd64 w2_hd128"
VARIANTS="${*:-$DEFAULT_VARIANTS}"

log() { echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*"; }

mkdir -p "$LOGDIR" "$ART"

# -----------------------------------------------------------------------------
# T0  preflight: a visible device is required before anything is measured
# -----------------------------------------------------------------------------
preflight() {
  log "T0 preflight"
  log "  hostname: $(hostname)"
  log "  date: $(date -u)"
  (mx-smi 2>/dev/null | head -20) > "$LOGDIR/mx_smi.log" 2>&1 || true
  (nvidia-smi 2>/dev/null | head -20) >> "$LOGDIR/mx_smi.log" 2>&1 || true
  "$PYTHON" - <<'PY' > "$LOGDIR/env.txt" 2>&1
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
try:
    import vllm
    print("vllm", vllm.__version__)
except Exception as exc:
    print("vllm_import_error", exc)
# The vendor reference of the benchmark is the MetaX flash-attention helper.
# It lives behind the vllm_metax plugin and pulls in triton, which needs
# MACA_HOME to be set; without it the import fails before any measurement.
try:
    from vllm_metax.v1.attention.backends.fa_utils import flash_attn_with_kvcache
    print("fa_utils_import", "ok")
except Exception as exc:
    print("fa_utils_import_error", exc)
PY
  cat "$LOGDIR/env.txt"
  if ! grep -q "cuda_available True" "$LOGDIR/env.txt"; then
    log "FATAL: torch cannot see an accelerator. Stopping before any measurement."
    return 1
  fi
  if ! grep -q "device_count 1" "$LOGDIR/env.txt"; then
    log "WARNING: expected exactly one visible device."
  fi
  if ! grep -q "fa_utils_import ok" "$LOGDIR/env.txt"; then
    log "FATAL: the vendor reference (vllm_metax flash_attn_with_kvcache) is not importable."
    log "       Every configuration compares against it, so the sweep cannot run."
    return 1
  fi
  command -v mxcc >/dev/null 2>&1 && log "  mxcc: $(command -v mxcc)" \
    || log "  mxcc: NOT FOUND (byte-level rebuild check will be recorded as unavailable)"
  return 0
}

# -----------------------------------------------------------------------------
# T1  upload integrity: the frozen shared objects must match their digests
# -----------------------------------------------------------------------------
verify_binaries() {
  log "T1 frozen binary integrity"
  local rc=0
  local dir="$REPO/csrc_native"
  for name in "${!FROZEN_SHA[@]}"; do
    local path="$dir/$name"
    if [ ! -f "$path" ]; then
      log "  MISSING $name"; rc=1; continue
    fi
    local got
    got="$(sha256sum "$path" | awk '{print $1}')"
    if [ "$got" = "${FROZEN_SHA[$name]}" ]; then
      log "  MATCH   $name"
    else
      log "  MISMATCH $name got=$got want=${FROZEN_SHA[$name]}"; rc=1
    fi
  done
  if [ "$rc" -ne 0 ]; then
    log "FATAL: frozen binary identity check failed. Not running any measurement."
  fi
  return $rc
}

# -----------------------------------------------------------------------------
# T2  release gate 6: is mxcc byte-level reproducible?
#
# The frozen build directory label recorded during Phase 1 was
# v1.6.0-dev-aaf3e16-20261031 while the project documents record
# 9d5fef6 as the source commit.  This step settles which statement holds.
# -----------------------------------------------------------------------------
rebuild_check() {
  log "T2 byte-level rebuild check (release gate 6)"
  local out="$LOGDIR/rebuild_check.txt"
  : > "$out"
  if ! command -v mxcc >/dev/null 2>&1; then
    echo "mxcc not available on this instance" >> "$out"
    log "  mxcc unavailable -> gate 6 recorded as NOT RUN"
    return 0
  fi
  (
    cd "$REPO/csrc_native" || exit 1
    bash build_mma_v16_candidate.sh > "$LOGDIR/rebuild_w4.log" 2>&1
    echo "W4 build rc=$?" >> "$out"
    MXFA_NWARP=3 MXFA_SINGLE_BUFFER=1 MXFA_V_TRANSPOSE=0 \
      MXFA_NATIVE_HALF_CONVERT=1 \
      bash build_mma_decode.sh _w3sbwbnh \
        -DMXFA_WARP_BARRIER=1 -DMXFA_Q_IN_K_BUFFER=0 -DMXFA_STRIDE_PAD=16 \
        > "$LOGDIR/rebuild_w3.log" 2>&1
    echo "W3 build rc=$?" >> "$out"
    sha256sum mxmmadec_w4sbwbnh.so mxmmadec_w3sbwbnh.so >> "$out" 2>&1
  )
  cat "$out"
  local w4 w3
  w4="$(grep 'mxmmadec_w4sbwbnh.so' "$out" | awk '{print $1}' | tail -1)"
  w3="$(grep 'mxmmadec_w3sbwbnh.so' "$out" | awk '{print $1}' | tail -1)"
  if [ "$w4" = "${FROZEN_SHA[mxmmadec_w4sbwbnh.so]}" ]; then
    log "  W4 rebuild REPRODUCIBLE (matches frozen digest)"
  else
    log "  W4 rebuild differs from frozen digest -> mxcc is NOT byte-reproducible"
  fi
  if [ "$w3" = "${FROZEN_SHA[mxmmadec_w3sbwbnh.so]}" ]; then
    log "  W3 rebuild REPRODUCIBLE (matches frozen digest)"
  else
    log "  W3 rebuild differs from frozen digest -> mxcc is NOT byte-reproducible"
  fi
  echo "w4_rebuild=$w4" >> "$out"
  echo "w3_rebuild=$w3" >> "$out"
  return 0
}

# -----------------------------------------------------------------------------
# T3..Tn  the sweeps themselves
# -----------------------------------------------------------------------------
run_variant() {
  local v="$1"
  local manifest="$ART/${v}_manifest.json"
  local sweep="$ART/${v}_sweep.json"
  local work="$ART/${v}_cases"
  if [ ! -f "$manifest" ]; then
    log "SKIP $v: manifest missing"
    return 0
  fi
  log "RUN $v"
  cd "$REPO" || return 1
  PYTHONPATH="$REPO" "$PYTHON" scripts/run_mma_v16_sweep.py \
    --manifest "$manifest" \
    --output "$sweep" \
    --work-dir "$work" \
    --timeout "$TIMEOUT" \
    --group-mode "$GROUP_MODE" \
    --resume >> "$LOGDIR/${v}_sweep.log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ]; then
    local done
    done="$("$PYTHON" -c "import json;d=json.load(open(r'$sweep'));print(d.get('run_state',{}).get('completed_logical_shape_count',0))" 2>/dev/null)"
    log "  $v finished rc=0, completed_shapes=${done:-?}"
  else
    log "  $v exited rc=$rc (resume with the same command to continue)"
  fi
  return 0
}

# -----------------------------------------------------------------------------
# Tn  archive everything with a checksum manifest
# -----------------------------------------------------------------------------
archive() {
  log "ARCHIVE"
  cd "$WORKDIR" || return 1
  # Depth 5 reaches the per-shape child files that the sweep writes under
  # artifacts/v16_ceiling_20261126/<variant>_cases/.  Those are the raw
  # measurements; the aggregated sweep JSON is derived from them.
  find artifacts logs repo/csrc_native -maxdepth 5 -type f \
    \( -name '*.json' -o -name '*.log' -o -name '*.so' -o -name '*.txt' \) \
    > "$LOGDIR/archive_files.txt" 2>/dev/null || true
  ( cd "$WORKDIR" && sha256sum $(cat "$LOGDIR/archive_files.txt" | tr '\n' ' ') \
      > "$LOGDIR/SHA256SUMS" 2>/dev/null ) || true
  ( cd "$WORKDIR" && find . -maxdepth 6 -type f \
      \( -name '*.json' -o -name '*.log' -o -name '*.so' -o -name '*.txt' \) \
      -print0 | tar --null -czf "$WORKDIR/mxfa_ceiling_$(date -u +%Y%m%d).tar.gz" --files-from=- ) \
    || true
  ls -la "$WORKDIR"/*.tar.gz 2>/dev/null || true
  log "archive written ($(wc -l < "$LOGDIR/archive_files.txt" 2>/dev/null || echo 0) files)"
}

main() {
  log "MXFlashAttn v1.6 ceiling probe session"
  log "  workdir=$WORKDIR  variants=$VARIANTS"
  preflight   || { log "STOP: preflight failed"; exit 1; }
  verify_binaries || { log "STOP: binary identity failed"; exit 1; }
  rebuild_check
  for v in $VARIANTS; do
    run_variant "$v"
  done
  archive
  log "SESSION DONE"
}

main "$@"
