#!/usr/bin/env bash
# Set up the VGC-Bench behaviour-cloning anchor (arena/runners/vgcbench_runner.py) OUTSIDE the project env:
#   - the vgc-bench source clone (MIT) at a pinned commit, under <workspace>/third_party/vgc-bench
#     (the runner imports vgc_bench.src.* from it and reads its data/{abilities,items,moves}.json vocabularies);
#   - the BC checkpoint results/saves_bc/seed1/100.zip of the HF model repo cameronangliss/vgc-bench-models (MIT) at a
#     pinned revision, under <workspace>/third_party/vgcbench-models/, sha256 checked;
#   - the venv <workspace>/arena-venvs/vgcbench (Python 3.12, CPU torch, SB3, the poke-env fork; exact pins in
#     arena/requirements-vgcbench.txt). torch / SB3 live ONLY there: the trainer and the engine never import them.
#
#   bash arena/setup_vgcbench.sh            (from the repo root; idempotent; ARENA_VENVS / VGCBENCH_THIRD_PARTY override)
#
# On the Mac run it under the memory guard: MEM_CAP_GB=6 bash scripts/memguard.sh bash arena/setup_vgcbench.sh
set -euo pipefail

VGCBENCH_REPO=https://github.com/cameronangliss/vgc-bench.git
VGCBENCH_COMMIT=d79f9532947ac114dce1dda2456a590afcd375b2      # 2026-07-25, last commit (dormant since)
HF_REPO=cameronangliss/vgc-bench-models
HF_REVISION=204c76741829ca0681629e41382043c385850d5c         # 2026-06-21 "Replace logs_bc with latest BC logs"
MODEL_PATH=results/saves_bc/seed1/100.zip
MODEL_SHA256=57f5edcab415cf6ccc1b6231923c8b66d3b1b7249b6b2562b97531471e4ca60b

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
WORKSPACE=$(dirname "$REPO")
TP=${VGCBENCH_THIRD_PARTY:-$WORKSPACE/third_party}
VENVS=${ARENA_VENVS:-$WORKSPACE/arena-venvs}

mkdir -p "$TP/vgcbench-models"
if [ ! -d "$TP/vgc-bench/.git" ]; then
  git clone -q "$VGCBENCH_REPO" "$TP/vgc-bench"
fi
git -C "$TP/vgc-bench" fetch -q origin "$VGCBENCH_COMMIT" 2>/dev/null || true
git -C "$TP/vgc-bench" -c advice.detachedHead=false checkout -q "$VGCBENCH_COMMIT"
echo "vgc-bench: $(git -C "$TP/vgc-bench" rev-parse HEAD)"

model="$TP/vgcbench-models/100.zip"
if [ ! -f "$model" ]; then
  curl -fsSL -o "$model.part" "https://huggingface.co/$HF_REPO/resolve/$HF_REVISION/$MODEL_PATH"
  mv "$model.part" "$model"
fi
got=$(shasum -a 256 "$model" | cut -d' ' -f1)
if [ "$got" != "$MODEL_SHA256" ]; then
  echo "model $model: sha256 $got != pinned $MODEL_SHA256" >&2
  exit 1
fi
echo "model: $model sha256 ok"

if [ ! -x "$VENVS/vgcbench/bin/python" ]; then
  uv venv -q -p 3.12 "$VENVS/vgcbench"
fi
# CPU-only torch: the PyTorch CPU index for torch, PyPI for the rest (on macOS the PyPI wheel is CPU/MPS anyway)
VIRTUAL_ENV="$VENVS/vgcbench" uv pip install -q --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -r "$HERE/requirements-vgcbench.txt"
"$VENVS/vgcbench/bin/python" -I -c "import torch, stable_baselines3, poke_env; print('venv ok: torch', torch.__version__, 'sb3', stable_baselines3.__version__)"
