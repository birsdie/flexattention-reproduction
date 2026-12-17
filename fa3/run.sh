#!/usr/bin/env bash
# Sets up the environment once, then runs the whole reproduction.
# AI-generated (Claude). Usage: bash run.sh
set -euo pipefail
cd "$(dirname "$0")"

report() { printf '::orx:: %s\n' "$1"; }
report '{"phase":"setup"}'

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1
nvidia-smi

STATE="${FLEXREPRO_STATE:-$HOME/.cache/flexattn-repro}"
mkdir -p "$STATE"
FLASH_ATTN_RELEASE="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2"
# One environment per set of requirements, reused by later runs.
VENV="$STATE/venv-$( (cat requirements.txt; echo "$FLASH_ATTN_RELEASE") | sha256sum | cut -c1-12)"

if [ ! -f "$VENV/.ready" ]; then
  rm -rf "$VENV"
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$VENV"
    install() { uv pip install --python "$VENV/bin/python" "$@"; }
  else
    python3 -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
    install() { "$VENV/bin/python" -m pip install "$@"; }
  fi
  install -r requirements.txt

  # FlashAttention-2 and FlashDecoding baselines: the prebuilt package for this
  # Python and PyTorch build. Without it the run goes on and leaves those two out.
  read -r PYTAG ABI < <("$VENV/bin/python" -c 'import sys, torch; print("cp%d%d" % sys.version_info[:2], "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")')
  WHEEL="flash_attn-2.8.3.post2%2Bcu12torch2.8cxx11abi${ABI}-${PYTAG}-${PYTAG}-linux_x86_64.whl"
  install --no-deps "$FLASH_ATTN_RELEASE/$WHEEL" \
    || echo "WARNING: flash-attn could not be installed; the fav2 and fakv baselines are left out"
  touch "$VENV/.ready"
fi

# FlashAttention-3 baseline: its own environment, because the package needs PyTorch 2.9+.
FLASH_ATTN_3="https://download.pytorch.org/whl/cu128/flash_attn_3-3.0.1-cp310-abi3-manylinux_2_28_x86_64.whl"
VENV3="$STATE/venv-fa3-$( (cat requirements-fa3.txt; echo "$FLASH_ATTN_3") | sha256sum | cut -c1-12)"
if [ ! -f "$VENV3/.ready" ]; then
  rm -rf "$VENV3"
  python3 -m venv "$VENV3"
  "$VENV3/bin/python" -m pip install --upgrade pip
  "$VENV3/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
    --extra-index-url https://pypi.org/simple -r requirements-fa3.txt
  "$VENV3/bin/python" -m pip install --no-deps "$FLASH_ATTN_3"
  touch "$VENV3/.ready"
fi
"$VENV3/bin/python" -c 'import torch, flash_attn_3, attn_gym.mods, attn_gym.masks.document_mask; print("FlashAttention-3", flash_attn_3.__version__, "loads with PyTorch", torch.__version__)'
export FA3_PYTHON="$VENV3/bin/python"

"$VENV/bin/python" -m pip freeze 2>/dev/null || uv pip freeze --python "$VENV/bin/python" || true

"$VENV3/bin/python" -m pip freeze || true

exec "$VENV/bin/python" bench/run_suite.py
