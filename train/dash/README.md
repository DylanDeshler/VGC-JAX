# Training dashboard (MVP, design 13 phase P1)

A self-hosted dashboard for `train/pilot_ppo.py` runs: run list with status and alerts, overview with the Elo hero chart,
PPO health and system pages. Stdlib Python server (no JAX, no GPU), static ES-module frontend, no build step, no
third-party services. Design: `docs/design/13-training-dashboard.md`.

```
train/dash/serve.py         HTTP server + JSON API (127.0.0.1 only)
train/dash/loaders.py       JSONL tailing by byte offset, session segmentation / resume dedupe, Elo fit loading, EMA
train/dash/alerts.py        run status + core alert rules (pure functions; thresholds in THRESHOLDS)
train/dash/fetch_assets.py  downloads the pinned ECharts build into web/vendor/ (sha256-verified, untracked)
train/dash/web/             index.html, style.css, js/{app,api,charts,ui}.js, js/pages/{runs,overview,ppo,system}.js
```

## First run

```
uv run python train/dash/fetch_assets.py              # once per checkout: web/vendor/echarts.min.js (Apache-2.0)
uv run python train/dash/serve.py --runs runs --port 8765
# open http://127.0.0.1:8765/
```

`--runs` is scanned recursively; every directory holding a `train_log.jsonl` is a run (its id is the path relative to
`--runs`). The page never loads anything from a CDN: without `fetch_assets.py` it shows a notice instead of charts.

## Live mode (on the training box, over an SSM port-forward)

On the box (in the repo checkout; numpy / JAX are not imported, so it never competes with the trainer):

```
uv run python train/dash/serve.py --runs runs --port 8765      # binds 127.0.0.1 only; e.g. inside tmux
```

On the laptop:

```
aws ssm start-session --target <instance> --document-name AWS-StartPortForwardingSession \
    --parameters portNumber=8765,localPortNumber=8765
# open http://127.0.0.1:8765/
```

(An SSH tunnel works the same way: `ssh -N -L 8765:127.0.0.1:8765 <host>`.) Nothing listens on a public interface;
keep `--host` at its default. Auto-refresh (5 / 15 / 60 s) fetches only the new bytes of each `train_log.jsonl`.

## Synced mode (copies on the laptop)

```
rsync -az --exclude '*.msgpack' <box>:<repo>/runs/ ./runs-synced/      # skip checkpoints / snapshots (large)
uv run python train/dash/serve.py --runs runs-synced
```

Re-run the rsync to update; the open page picks up the new lines on its next refresh (a rewritten / shorter log is
detected and reloaded). Status is computed against the laptop's clock, so a stale copy of a running run reads as
stalled / crashed ("no heartbeat for N min") until it is synced again.

## Status

From `heartbeat.json` (phase + age) and the log's age (`alerts.run_status`):

| status     | rule |
|------------|------|
| finished   | heartbeat phase `done` |
| compiling  | phase `compiling`, heartbeat younger than 45 min |
| evaluating | phase `eval`, younger than max(10 min, 3 x median `eval_seconds`) |
| live       | phase `train` / `ckpt`, younger than max(10 min, 5 x median log period) |
| stalled    | past those limits |
| crashed    | heartbeat older than 1 h (the trainer writes no crash marker, so a dead process and a hung one look the same until then) |

Runs from before `heartbeat.json` existed use the log's age only.

## Data rules

- Sessions: a log line starts a new session when its `session` changes or its `update` goes backwards; on overlapping
  updates (a crash after the last checkpoint replays updates) the later session wins. Charts break the line at each
  resume and draw a "resume" marker.
- Elo comes from the latest Bradley-Terry fit (`elo/ratings.json` + `elo/ratings_se.json`), with a ±1.96 SE band; the
  `eval/elo` values in `train_log.jsonl` go stale at each refit and are shown only as faint dots.
- `err/turn_cap` is a truncation statistic, not an engine error (excluded from the engine-error alert).
- Host memory (`host/*`) is reported by the trainer on Linux only; GPU memory (`gpu/*`) only where JAX exposes
  `memory_stats()`.

## API (JSON; NaN / Infinity are sent as null)

| endpoint | content |
|----------|---------|
| `/api/runs` | every run: status, update, hours, latest Elo (+ sparkline points), battles/s, memory headroom, alerts |
| `/api/run?run=<id>` | config, sessions.jsonl, heartbeat, status, segments, alerts, diagnostics updates, thresholds |
| `/api/log?run=<id>&offset=<bytes>` | log lines from that byte offset (each with `_seg`), `next_offset`, `reset`, segments with `cutoff` |
| `/api/elo?run=<id>` | ratings, SE, snapshot curve, bot ratings, game aggregates (per player, per pair) |
| `/api/alerts?run=<id>` | status + alerts |
| `/api/diag?run=<id>&update=<u>` | `diagnostics/diag_<u>.json` |

## Extending

New pages (evaluation, league, behaviour, belief, compare, replays): add `web/js/pages/<name>.js` exporting
`title` and `render(ctx)` (ctx: `run` = RunData with `metrics()`, `evals()`, `kept()`, `meta`, `elo`; `x` = x-axis
mapper; `state`; `resumeXs`; `group` = crosshair group) and register it in `RUN_PAGES` in `web/js/app.js`. New data:
add a loader in `loaders.py` and an endpoint in `serve.py` (`Handler._api`). New alert rules: a pure function in
`alerts.py` called from `evaluate`, thresholds in `THRESHOLDS`.

## Tests

`uv run pytest tests/unit/test_dash_loaders.py tests/unit/test_dash_alerts.py tests/unit/test_dash_serve.py` (synthetic
fixtures, no JAX).
