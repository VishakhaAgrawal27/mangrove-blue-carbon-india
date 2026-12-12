#!/bin/bash
# Idempotent environment setup for the mangrove pipeline.
# Creates/reuses a Python venv and installs requirements. Safe to re-run.
#
# IMPORTANT (Ada): /scratch is node-local and purged ~7 days. All jobs in this project are
# pinned to gnode068 (--nodelist=gnode068) so the single ./.venv on that node's /scratch is
# reused by every phase. gnode068 carries NVIDIA driver 580.x (CUDA 12.x capable), so the
# venv installs the CUDA build of torch and the SAME venv serves CPU phases too (torch just
# reports cuda unavailable when no GPU is allocated to the job).
#
# torch variant selection:
#   GPU=auto (default) -> CUDA build IF an NVIDIA driver is present on this node, else CPU.
#   GPU=1              -> force CUDA build (cu126).
#   GPU=0              -> force CPU build.
# The chosen variant is recorded in the venv marker; switching variants forces a torch
# reinstall instead of being silently skipped (this was a real bug: a CPU-torch venv was
# reused on the GPU phase, so training ran on CPU).
#
# Usage:
#   ./setup_env.sh                 # auto-detect (CUDA on gnode068)
#   GPU=0 ./setup_env.sh           # force CPU torch
#   FORCE=1 ./setup_env.sh         # reinstall everything
set -euo pipefail
cd "$(dirname "$0")"

PYBIN="${PYBIN:-/usr/local/apps/python-3.12.4/bin/python3}"
VENV="${VENV:-$PWD/.venv}"
GPU="${GPU:-auto}"
CUDA_CHANNEL="cu126"   # driver 580.x on gnode068 supports CUDA 12.6; torch 2.12.0+cu126 exists

if [ ! -x "$PYBIN" ]; then
  PYBIN="$(command -v python3)"
fi

# ---- resolve the torch variant (cpu vs cuXXX) ----
if [ "$GPU" = "1" ]; then
  VARIANT="$CUDA_CHANNEL"
elif [ "$GPU" = "0" ]; then
  VARIANT="cpu"
else  # auto: CUDA only if this node actually has an NVIDIA driver
  if [ -e /proc/driver/nvidia/version ] || command -v nvidia-smi >/dev/null 2>&1; then
    VARIANT="$CUDA_CHANNEL"
  else
    VARIANT="cpu"
  fi
fi

echo "[setup] python:  $PYBIN ($($PYBIN --version))"
echo "[setup] venv:    $VENV"
echo "[setup] torch:   $VARIANT  (GPU=$GPU)"

if [ ! -d "$VENV" ]; then
  "$PYBIN" -m venv "$VENV"
  echo "[setup] created venv"
else
  echo "[setup] reusing existing venv"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel setuptools >/dev/null

# Variant-aware marker: <variant> recorded so a cpu<->cuda switch is NOT skipped.
MARK="$VENV/.deps_installed"
if [ -f "$MARK" ] && [ "$(cat "$MARK" 2>/dev/null)" = "$VARIANT" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "[setup] deps already installed for variant '$VARIANT' (FORCE=1 to reinstall)."
  python -c "import ee,torch,rasterio,xgboost,sklearn,xarray; \
print('[setup] import OK | torch', torch.__version__, '| cuda build', torch.version.cuda)"
  exit 0
fi

if [ -f "$MARK" ]; then
  echo "[setup] variant change '$(cat "$MARK" 2>/dev/null)' -> '$VARIANT': reinstalling torch."
fi

if [ "$VARIANT" != "cpu" ]; then
  echo "[setup] installing CUDA torch ($VARIANT)"
  # pip considers an already-installed 2.12.0+cpu as satisfying `torch` (the +cpu/+cuXXX
  # local tag is ignored for version matching), so a plain `pip install torch` is a no-op
  # and silently keeps the CPU build. Uninstall first so the CUDA wheel actually lands.
  CUR_BUILD="$(python -c 'import torch,sys; print(torch.version.cuda or "")' 2>/dev/null || echo "")"
  if [ -z "$CUR_BUILD" ]; then
    echo "[setup] removing existing CPU/none torch before CUDA install"
    pip uninstall -y torch >/dev/null 2>&1 || true
  fi
  pip install --index-url "https://download.pytorch.org/whl/$VARIANT" torch
  REQ_NOGPU="$(mktemp)"
  grep -v '^torch' requirements.txt > "$REQ_NOGPU"
  pip install -r "$REQ_NOGPU"
  rm -f "$REQ_NOGPU"
else
  echo "[setup] installing CPU torch"
  pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
fi

python -c "import ee,torch,rasterio,xgboost,sklearn,xarray,geopandas,netCDF4; \
print('[setup] import OK | torch', torch.__version__, '| cuda build', torch.version.cuda)"
echo "$VARIANT" > "$MARK"
echo "[setup] DONE ($VARIANT)."
