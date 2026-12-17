#!/usr/bin/env bash
# Sets up the environment once, then runs one part of the reproduction.
# AI-generated (Claude, Llama option by Codex).
#   bash run.sh kernels   attention kernels: Fig. 7, 8, 9, 12 (bench/)
#   bash run.sh e2e       whole model with gpt-fast, SDPA vs FlexAttention: Fig. 11 (e2e/)
#   bash run.sh llama31   Llama 3.1-8B at five context lengths (requires model access)
#   bash run.sh llama31_newtokens   Llama 3.1-8B at 16k, varying reply length
#   bash run.sh newtokens           Mistral-7B at 16k, varying reply length
#   bash run.sh fa3       kernels again with FlashAttention-3 as a baseline: Fig. 7 (fa3/)
#   bash run.sh           the same as "bash run.sh e2e"
set -euo pipefail
cd "$(dirname "$0")"

SUITE="${1:-${FLEXREPRO_SUITE:-e2e}}"
case "$SUITE" in fa3) exec bash fa3/run.sh ;; kernels|e2e|llama31|llama31_newtokens|newtokens) ;; *) echo "unknown part '$SUITE': use kernels, fa3, e2e, llama31, llama31_newtokens or newtokens" >&2; exit 2 ;; esac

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

if command -v uv >/dev/null 2>&1; then
  make_venv() { uv venv --python 3.12 "$VENV"; }
  install() { uv pip install --python "$VENV/bin/python" "$@"; }
else
  make_venv() { python3 -m venv "$VENV"; "$VENV/bin/python" -m pip install --upgrade pip; }
  install() { "$VENV/bin/python" -m pip install "$@"; }
fi

if [ ! -f "$VENV/.ready" ]; then
  rm -rf "$VENV"
  make_venv
  install -r requirements.txt

  # FlashAttention-2 and FlashDecoding baselines: the prebuilt package for this
  # Python and PyTorch build. Without it the run goes on and leaves those two out.
  read -r PYTAG ABI < <("$VENV/bin/python" -c 'import sys, torch; print("cp%d%d" % sys.version_info[:2], "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")')
  WHEEL="flash_attn-2.8.3.post2%2Bcu12torch2.8cxx11abi${ABI}-${PYTAG}-${PYTAG}-linux_x86_64.whl"
  install --no-deps "$FLASH_ATTN_RELEASE/$WHEEL" \
    || echo "WARNING: flash-attn could not be installed; the fav2 and fakv baselines are left out"
  touch "$VENV/.ready"
fi

if [ "$SUITE" = kernels ]; then
  "$VENV/bin/python" -m pip freeze 2>/dev/null || uv pip freeze --python "$VENV/bin/python" || true
  exec "$VENV/bin/python" bench/run_suite.py
fi

# The end-to-end part adds gpt-fast's requirements to the same environment.
E2E_MARK="$VENV/.e2e-$(sha256sum requirements-e2e.txt | cut -c1-12)"
if [ ! -f "$E2E_MARK" ]; then
  install -r requirements-e2e.txt
  touch "$E2E_MARK"
fi
"$VENV/bin/python" -m pip freeze 2>/dev/null || uv pip freeze --python "$VENV/bin/python" || true
if [ "$SUITE" = llama31_newtokens ]; then
  exec "$VENV/bin/python" e2e/run_e2e_llama31_newtokens.py
fi
if [ "$SUITE" = llama31 ]; then
  exec "$VENV/bin/python" e2e/run_e2e_llama31.py
fi
if [ "$SUITE" = newtokens ]; then
  exec "$VENV/bin/python" e2e/run_e2e_newtokens.py
fi
exec "$VENV/bin/python" e2e/run_e2e.py
