#!/usr/bin/env bash
# One-shot GPU bring-up for a rented box (RunPod or similar): setup -> smoke segment on the REAL config (one compile)
# -> gate -> the same run resumed open-ended (compile-cache hit) + dashboard on 127.0.0.1.
#
#   GH_TOKEN=<read token if the repo is private> bash run_gpu.sh            # everything
#   STAGE=setup|smoke|long|dash bash run_gpu.sh                            # one stage
#
# Knobs (env): ROOT (default $HOME/vgc), BRANCH (integration), RECIPE (ppo), ENVS ("2048 1024 512": tried in order,
# halving on out-of-memory), SMOKE_UPDATES (60), EVAL_EVERY_SMOKE (20), EVAL_EVERY (50), EXTRA (more pilot flags),
# AUTO_LONG (1: start the long run when the gate passes; 0: stop after the gate).
# Arena ladder ratings are off here (no Node / bot venvs on the GPU box): rate saved snapshots on the CPU box.
set -uo pipefail
ROOT=${ROOT:-$HOME/vgc}; BRANCH=${BRANCH:-integration}; RECIPE=${RECIPE:-ppo}
ENVS=${ENVS:-"2048 1024 512"}; SMOKE_UPDATES=${SMOKE_UPDATES:-60}; EVAL_EVERY_SMOKE=${EVAL_EVERY_SMOKE:-20}
EVAL_EVERY=${EVAL_EVERY:-50}; EXTRA=${EXTRA:-}; AUTO_LONG=${AUTO_LONG:-1}; STAGE=${STAGE:-all}
REPO=$ROOT/VGC-JAX; LOGS=$ROOT/logs; RUNS=$ROOT/runs
mkdir -p "$LOGS" "$RUNS"
export PATH=$HOME/.local/bin:$PATH
# RunPod's container env sets LD_LIBRARY_PATH to the image's CUDA, which hides the pip CUDA wheels jax[cuda12] needs
# ("Unable to load cuSPARSE" -> silent CPU fallback). The wheels locate their own libraries.
unset LD_LIBRARY_PATH
export JAX_COMPILATION_CACHE_DIR=$ROOT/jax_cache XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.92}
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOGS/run_gpu.log"; }

setup() {
  log "setup: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader) | $(nproc) cores |" \
      "$(free -g | awk '/Mem/{print $2}') GB RAM | $(df -h "$ROOT" | awk 'NR==2{print $4}') disk free"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  if [ ! -d "$REPO/.git" ]; then
    url=https://github.com/DylanDeshler/VGC-JAX.git
    [ -n "${GH_TOKEN:-}" ] && url=https://x-access-token:${GH_TOKEN}@github.com/DylanDeshler/VGC-JAX.git
    git clone -q --depth 50 -b "$BRANCH" "$url" "$REPO" || { log "clone failed"; exit 1; }
    git -C "$REPO" remote set-url origin https://github.com/DylanDeshler/VGC-JAX.git   # no token left on disk
  fi
  cd "$REPO" && uv sync -q --extra gpu && log "setup ok: $(git log --oneline -1)"
  uv run python -c "import jax; print(jax.devices())" | tee -a "$LOGS/run_gpu.log"
  uv run python -c "import jax, sys; sys.exit(jax.default_backend() != 'gpu')" \
    || { log "setup: JAX has no GPU backend (see the device line above); refusing to train on CPU"; exit 1; }
}

gpu_sampler() {   # every 15 s: time, used MiB, total MiB, util %
  while true; do
    nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits \
      | tr -d ' ' >> "$LOGS/gpu_mem.csv"; sleep 15
  done
}

smoke() {
  cd "$REPO"
  gpu_sampler & SP=$!
  for n in $ENVS; do
    OUT=$RUNS/pilot/md_${RECIPE}_n$n
    log "smoke: $RECIPE, $n envs, $SMOKE_UPDATES updates -> $OUT"
    uv run python -u train/pilot_ppo.py --recipe="$RECIPE" --env=real --num_envs="$n" --total_updates="$SMOKE_UPDATES" \
      --eval_every="$EVAL_EVERY_SMOKE" --out_dir="$OUT" $EXTRA > "$LOGS/smoke_n$n.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ] && grep -qE "RESOURCE_EXHAUSTED|Out of memory|OOM" "$LOGS/smoke_n$n.log"; then
      log "smoke: out of memory at $n envs, halving"; continue
    fi
    echo "$OUT" > "$LOGS/run_dir"
    log "smoke: exit $rc; first update: $(grep -m1 'first update done' "$LOGS/smoke_n$n.log" | cut -c1-200)"
    break
  done
  kill $SP 2>/dev/null
  [ -f "$LOGS/run_dir" ] || { log "smoke: no batch size fit"; exit 1; }
  uv run python scripts/gpu/gate.py "$(cat "$LOGS/run_dir")" --gpu-csv "$LOGS/gpu_mem.csv" \
    --min-updates "$SMOKE_UPDATES" | tee "$LOGS/gate.txt"
  grep -q "GATE PASS" "$LOGS/gate.txt"
}

long() {
  cd "$REPO"; OUT=$(cat "$LOGS/run_dir")
  n=$(basename "$OUT" | sed 's/.*_n//')
  log "long: resuming $OUT open-ended ($n envs, evals every $EVAL_EVERY)"
  gpu_sampler > /dev/null 2>&1 &
  nohup uv run python -u train/pilot_ppo.py --recipe="$RECIPE" --env=real --num_envs="$n" --total_updates=0 \
    --eval_every="$EVAL_EVERY" --out_dir="$OUT" --init_from=resume $EXTRA >> "$LOGS/long.log" 2>&1 &
  log "long: pid $! (tail -f $LOGS/long.log)"
}

dash() {
  cd "$REPO"
  # charts library (pinned + sha256-checked); the replay viewer's sprite data follows in the background
  [ -f train/dash/web/vendor/echarts.min.js ] || uv run python train/dash/fetch_assets.py --no-sprites >> "$LOGS/dash.log" 2>&1
  nohup uv run python train/dash/fetch_assets.py >> "$LOGS/dash_assets.log" 2>&1 &
  nohup uv run python train/dash/serve.py --runs "$RUNS" --port 8765 > "$LOGS/dash.log" 2>&1 &
  log "dashboard on 127.0.0.1:8765 (ssh -L 8765:127.0.0.1:8765 <box>)"
}

case "$STAGE" in
  setup) setup ;; smoke) smoke ;; long) long ;; dash) dash ;;
  all) setup || exit 1; dash
       if smoke; then [ "$AUTO_LONG" = 1 ] && long || log "gate passed; AUTO_LONG=0, not starting the long run"
       else log "GATE FAILED: not starting the long run (see $LOGS/gate.txt)"; exit 1; fi ;;
  *) echo "unknown STAGE $STAGE"; exit 2 ;;
esac
