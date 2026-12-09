# 13 — Training dashboard (design, 2026-12-08)

Self-hosted dashboard for PPO self-play runs: health, progress, Elo, league, behaviour, Bo1 belief, system, run
comparison, and battle playback with per-decision policy introspection. No third-party services.

## Decisions (user, 2026-12-08)
1. **Live and synced.** One server serves either the live run dir on the training box (behind an SSM / SSH
   port-forward, bound to 127.0.0.1) or rsynced copies on a laptop.
2. **Replays.** Capture N = 10 random battles per evaluation (not per opponent). Retain replays of the current best
   snapshot by Elo plus the 3 most recent evaluations; prune the rest.
3. **Elo comparable across runs.** Shared anchor pool (random, heuristic, a few frozen reference checkpoints with
   fixed ratings); every eval of every run plays the anchors (plus recent snapshots for forgetting checks); the
   Bradley-Terry fit holds anchor ratings fixed. Ratings then share one scale across runs / sweeps and old snapshots
   stop drifting at each refit.
4. **Showdown export.** After the custom viewer: engine events -> PS protocol is built anyway for the log; an export
   wraps it in a standalone replay HTML (check the PS client licence; self-host its assets to stay offline).
5. **Sprites.** Local sprite cache for the species id space (a few MB, downloaded once, untracked like data/raw,
   browser-cached).

## Stack
`train/dash/`: stdlib-Python server (`serve.py`, ThreadingHTTPServer, 127.0.0.1) + static ES-module frontend with
vendored ECharts (uPlot for dense series), no build step, numpy only for npz decoding (no JAX / GPU: never competes
with the trainer). Loaders read the trainer's files as written (JSONL / JSON / CSV), tail JSONL incrementally by
byte offset, segment resumed sessions (an `update` that goes backwards starts a new session; the later session wins
on overlap), downsample for display (LTTB). Rejected: TensorBoard / W&B-local / MLflow / Aim (no league or playback,
second source of truth), Streamlit / Dash (playback scrubbing and synced crosshairs fight the framework).

## Data today and new logging
Existing: `config.json`, `train_log.jsonl` (metric lines every log_interval; eval lines every eval_every),
`diagnostics/diag_<u>.json` (metrics, eval, Elo ratings, league: hof_update / hof_wins / hof_games / opp_cur),
`elo/games.jsonl`, `elo/ratings.json`, `elo.csv`, snapshots, checkpoints, sweep `trials.jsonl`.

Quirks: Elo in train_log goes stale (every eval refits all ratings; chart from the latest fit); resumes duplicate
updates; no wall-clock timestamps; config.json overwritten on resume; metrics are single-update snapshots;
`err/turn_cap` is a truncation statistic, not an error; self-play win_rate ~0.5 by construction (use vs-HoF / evals).
Fixed already: Elo game counts under split evaluation (num_envs battles, not eval_envs).

New logging, P0 (host only, no recompile): L1 `ts`, `session`, `wall_hours`; L2 `sec_per_update`, `battles_per_sec`,
`decisions_per_sec`; L3 host RSS / HWM / MemAvailable / MemTotal; L4 `eval_seconds`, `eval/<opp>/n`; L5
`sessions.jsonl` (argv, config, resumed_from, device, git hash); L6 `heartbeat.json` (update, ts, phase); L7 Elo
standard errors from the BT Hessian diagonal. P2 (jitted, one recompile): L8 end reason, victory margin, megas used,
team kind; L9 turn histogram, normalised entropy; L10 grad-clip fraction; L11 species usage / wins / lead pairs;
L12 PFSP weights. P3: replay capture.

## Pages
Runs (status pill, Elo sparkline, throughput, memory headroom, alerts) · Overview (alert banner, KPI tiles, Elo vs
update hero chart with SE band and bot reference lines, sparkline grid) · PPO health (synced small multiples: losses,
EV, entropy, KL to uniform, approx KL vs target, epochs used, clip fraction, grad norm, adv std, lr, non-finite) ·
Evaluation (Elo latest fit / fit history, matchup table with Wilson CIs, win rate vs bots, snapshot head-to-head
heatmap, expected-vs-observed score) · League (HoF win rates, PFSP weights, league heatmap over time, PFSP entropy) ·
Behaviour (action mix, mega / switch rates, turn histogram, end reasons, margin, team kind, species usage) · Belief
(maxp, overflow, off-prior; from replays: true-skeleton posterior vs turn, calibration) · System (throughput, GPU /
host memory vs limits, eval cost, sessions Gantt) · Compare / Sweeps (run overlay, config diff, parallel coordinates)
· Replays. Design rules: no dual y-axes (small multiples + synced crosshair), x-axis selectable (update / env steps /
train hours / wall clock), raw faint + EMA, resume and eval markers, colour = run / opponent, status colours only
with icon + label, table toggle per chart, separate dark-mode palette.

## Playback
Capture in `Trainer._evaluate_split` (host loop over the shared env step): 10 random envs per eval, device buffers
[n_steps, K, ...] fetched once at the end: actions, has_decision, done, reward, turn, error flags, the PublicEvents
ring slice per step (overflow flagged), both seats' observations at decision steps (truth + each perspective + Bo1
belief), and `P.introspect` (preview top-k, slot-A log-probs, slot-B given A, joint top-k, value, entropy) for the
learner and snapshot opponents. Keep the RNG keys so deterministic re-simulation stays possible later. On disk:
`replays/index.jsonl` (filters: update, opponent, outcome, turns, end reason, error flags, species, value swing) +
`replays/u<update>/<id>.npz`, materialised to cached `battle.json` on first view. `train/dash/protocol_out.py`
inverts `oracle/lib/protocol.js` (records -> PS protocol lines), round-trip tested through `reduce()`. Viewer: board
(actives, bench, HP bars, status, boosts, volatiles, items / abilities revealed vs truth, side conditions, field;
perspective toggle learner / opponent / omniscient), tabs (decision: top actions, value, entropy; belief: top
skeletons vs truth, SP mean ± std; log: PS-style text, click to seek), timeline scrubber with value and HP-sum strips,
keyboard stepping, battle picker with filters.
P3 status (2026-12-08): built and tested on the mock env + oracle-trace fixtures (train/dash/README.md "Replays").
Capture costs one extra jitted program per eval step on the K-slice; real-env buffers 16.7-17.7 MiB for K = 10 x 160
steps (eval_shape). Still to verify on a GPU: the real-env capture compiles and runs, engine boards / events /
belief look right, and the step-events output adds no measurable rollout cost.

## Alerts (dashboard banner + optional local watcher with macOS notifications)
red: any non-finite / skipped grad / belief non-finite; engine error bits except turn_cap; stalled (no log > max(10
min, 5x median period) in train phase; compiling > 45 min; eval > 3x median); crash; host memory > 93% or available
< 2 GB. amber: approx KL > 2x target in 3 of 5; epochs used < 0.25 for 10 lines; clip > 0.3 sustained; entropy
collapse; EV < 0.2 after 500 updates (red < 0) or drop > 0.3 from trailing max; grad norm > 5x median; throughput <
0.7x trailing-1h median; GPU memory > 92%; host memory > 85%; trunc rate > 0.2; eval finished < 0.98; Elo regression
(< trailing max - 2 SE twice); forgetting (new snapshot < 0.45 vs a recent one). info: plateau; low PFSP entropy.

## Build plan
P0 logging fixes (0.5 d) · P1 MVP: server, loaders, Runs, Overview with Elo hero, PPO health, System, core alerts,
access README (2-3 d) · P2 Evaluation, League, Behaviour, Belief aggregates, L8-L12 (2-3 d) · P3 playback: capture,
introspection, protocol conversion, viewer, picker (5-7 d) · P4 shared-anchor Elo league, compare / sweeps, rollout
error capture, Showdown export, sprites, watcher, baked snapshot export (3-4 d).
