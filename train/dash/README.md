# Training dashboard (design 13, phases P1 - P3)

A self-hosted dashboard for `train/pilot_ppo.py` runs: run list with status and alerts, overview with the Elo hero chart,
PPO health, evaluation, league, behaviour, belief and system pages, and battle playback (replays). Stdlib Python server (no JAX, no GPU), static ES-module frontend, no build step, no
third-party services. Design: `docs/design/13-training-dashboard.md`.

```
train/dash/serve.py         HTTP server + JSON API (127.0.0.1 only)
train/dash/loaders.py       JSONL tailing by byte offset, session segmentation / resume dedupe, Elo fit loading, EMA
train/dash/alerts.py        run status + core alert rules (pure functions; thresholds in THRESHOLDS)
train/dash/fetch_assets.py  downloads the pinned ECharts build into web/vendor/ (sha256-verified, untracked) and the
                            replay viewer's names / sprites into web/assets/ (untracked, third-party data)
train/dash/replay.py        replay npz -> battle.json (cached), index queries, belief calibration (numpy only)
train/dash/protocol_out.py  engine PublicEvents records -> Pokemon Showdown protocol lines (inverse of protocol.js)
train/dash/dex.py           display names for engine ids (web/assets/dex.json, title-case fallback)
train/dash/oracle_fixture.py  viewer battles from oracle traces (laptop testing without the engine)
train/dash/web/             index.html, style.css, js/{app,api,charts,ui}.js, js/pages/{runs,overview,ppo,evaluation,
                            league,behaviour,belief,system,replays,common}.js, js/pages/replay_model.js (the viewer's
                            DOM-free frame / board / readable-log / narration logic, node-tested)
```

## First run

```
uv run python train/dash/fetch_assets.py              # once per checkout: web/vendor/echarts.min.js (Apache-2.0) and
                                                      # web/assets/ (dex.json + ~840 sprites, 1.4 MB, ~5 min the first
                                                      # time: sequential, polite; --no-sprites skips it)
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
| `/api/diag?run=<id>&update=<u>` | `diagnostics/diag_<u>.json` (full: species usage, lead pairs) |
| `/api/replays?run=<id>&...` | `replays/index.jsonl` rows matching `update_min`, `update_max`, `opponent`, `outcome`, `turns_min`, `turns_max`, `end_reason`, `errors=1`, `species` (substring), `swing_min`; newest first; `facets` over all rows |
| `/api/replay?run=<id>&id=<battle>` | one battle as battle.json (format: `train/dash/replay.py` docstring), materialised from its npz on first view and cached next to it (`<id>.battle.json`; rebuilt when the npz, the format or dex.json changes) |
| `/api/replay_belief?run=<id>` | belief calibration over the captured Bo1 battles: true-skeleton posterior by turn (mean, IQR), top-skeleton reliability (10 bins) |
| `/api/diags?run=<id>` | `diags`: one compact summary per evaluation (Elo fit at that eval, eval results, league table + PFSP weights / entropy / #filled, top-40 species usage); `evals`: per (update, opponent) eval results with Wilson 95% CIs |

## Pages (P2)

- **Evaluation**: Elo latest fit (±1.96 SE) over a faint fan of the fits made at earlier evaluations (from
  `diag_<u>.json` `elo`); matchup table of the latest snapshot (battles, win / score with Wilson 95% CIs, the latest
  fit's expected score, turns, finished fraction); win rate vs the bots and pooled score vs earlier snapshots over
  updates with CI bands; head-to-head heatmap from `elo/games.jsonl` (row vs column score, diverging ramp centred on
  0.5; the last 48 snapshots); expected-vs-observed score per pair (Wilson bars, y = x reference); eval turns /
  finished fraction / seconds.
- **League** (selected evaluation): hall-of-fame EMA win rate per snapshot with the PFSP draw weight as a separate strip
  below (shared x, separate y); each env group's current opponent; league heatmap (eval x snapshot, EMA win rate);
  PFSP weight entropy vs log #filled slots; win rate / battles vs HoF, mid-battle opponent switches.
- **Behaviour**: 100%-stacked slot-action mix (move / switch / pass; mega and ally-target as separate panels),
  mega-evolution rate per battle, entropy split (preview / battle, normalised), battle length, truncation rate,
  turn-histogram heatmap over updates, end reasons (stacked), victory-margin histogram (last 10% of lines), win rate
  and battles by team kind, species usage of the selected window (top 30 bars + win-rate-when-brought dots with
  Wilson CIs), usage-rank bump chart (top 8), lead-pair table.
- **Belief**: belief/maxp, off_prior, overflow, nonfinite over updates; from the replays: posterior on the opponent's
  true skeleton vs turn (mean + IQR) and a reliability diagram of the top skeleton (placeholder card until a Bo1 run
  has captured battles).

## Replays (P3)

Capture: every evaluation of `train/pilot_ppo.py` (split mode, the default) records `--replay_n` (10) battles drawn at
random among all of its battles into `{run}/replays/` (`train/replays.py`: npz per battle + `index.jsonl`; kept: the
best snapshot by Elo of the latest fit and the 3 most recent evaluations). `split=False` captures nothing.

- **Picker** (`#/run/<id>/replays`): filters (update range, opponent, outcome, turns, end reason, errors only,
  species contains, value swing >), small multiples of the learner's value per decision, results table (brought
  teams as sprites, entropy, min value, max swing, value sparkline), random battle.
- **Viewer** (`#/run/<id>/replays/<battle>`): board with the opponent on top and the learner below (actives with
  sprite, HP bar, status, boosts, volatiles, item / ability: unknown as `?`, and in omniscient mode the truth with
  what the other side has not seen in grey italics; bench pips with HP; unseen opponent mons as `?`; side conditions
  and field with turns), perspective toggle learner / opponent / omniscient, team preview at step 0. Tabs: Decision
  (slot A top 8 with readable labels, slot B given the chosen A, joint top 5, preview top 5, value with its change,
  normalised entropy; learner or a snapshot opponent), Belief (per opponent sheet: top 3 skeletons vs truth, SP mean
  ± std vs true SPs), Log (PS-style text grouped by turn from the protocol lines; current line highlighted; click to
  seek). Timeline: play / pause (space), ± event (← →), ± decision, ± turn (Shift+← →), speed, a position slider, the
  value of both seats and the HP-fraction sums as two stacked strips (shared step axis), turn ticks, faint and error
  markers; click the chart to seek. Between decision boards the board follows the events (HP, faints, switches,
  status, boosts, field / side conditions). Following a battle on the board alone: a header with the turn (or team
  preview / leads / end) and phase (moves, replacing fainted mons), a caption with the current event in words (the
  same text as the Log tab, damage / heal as "94% → 89%"; at a decision step what each introspected seat chose) and
  the last 3 events greyed above it; the acting mon gets a solid outline and an "acting" label, its targets a dashed
  one and a "target" label; an HP bar that changed flashes red / green with a signed delta. Play holds each frame
  about 1 to 1.5 s at 1x (moves and faints longer, empty steps short), speed 0.5x to 8x.
- Sprites: `web/assets/` from `fetch_assets.py` (Showdown gen5 sprites; species without one get a text card with
  type colours). Never commit them.
- Laptop testing without the engine: `train/dash/oracle_fixture.py` turns oracle traces (`oracle.js gen --events`)
  into a run dir of viewer battles (boards from PS's projections; the policy part is synthetic and labelled).

Line panels draw each series twice, raw (thin, faint: `--raw-alpha`) and EMA (thick, solid; the smoothing slider);
their legends key the two the same way (a raw / EMA key per panel, the overview's sparkline grid has one for the
grid; tooltips use the same swatches); multi-series panels keep one colour per series.
Every time-series chart draws faint dotted verticals at evaluations (thinned to 40) and solid ones at resumes. Fields a
run never logged render as "not logged in this run"; PFSP weights of runs from before `league.pfsp_p` are derived from
the logged EMA counts and the run's config (flagged "derived"). `?theme=light|dark` in the URL forces a theme.

## Trainer diagnostics read by the P2 pages (train/ppo.py, train/pilot_ppo.py)

Per log line (one rollout, learner seat, finished battles):

| key | meaning |
|-----|---------|
| `end/{none,ko,turn_cap,tie,error}` | share of finished battles by `EpisodeStats.end_reason` (mock env: ko / turn_cap) |
| `turns/hist` | 21 counts: turns in [0,2), [2,4), ..., [38,40), [40, inf) |
| `margin/hist` | 9 counts: learner minus opponent remaining mons, -4 .. +4 |
| `margin/winner_left` | mean remaining mons of the winner (decisive battles) |
| `ep/mega_rate`, `ep/mega_rate_opp` | share of finished battles in which the learner / opponent mega evolved |
| `team/{meta,mutated,generated}/episodes`, `.../win_rate` | by the learner team's kind (win rate 0 when no battles: mask with episodes) |
| `entropy_norm`, `entropy_norm_preview`, `entropy_norm_battle` | entropy / log #legal choices (first epoch) |
| `entropy_preview`, `entropy_battle` | mean entropy of team-preview / battle decisions (first epoch) |
| `grad_clip_frac` | share of applied minibatches with gradient norm > max_grad_norm |

Per evaluation in `diagnostics/diag_<u>.json`: `league.pfsp_p` (P(slot | a snapshot is drawn), as
`Trainer._sample_opps`; `latest_frac` is drawn first), `league.latest_frac`, `league.sampling`; `usage` = the
learner's species usage over the battles finished since the previous evaluation (`since_update`, `until_update`,
`episodes`, `species` = [{id, name, team, brought, wins}] (team: on the sheet; wins: brought in a won battle),
`lead_pairs` = top 30 [{a, b, n, wins}], `lead_pairs_distinct`), accumulated on device in `Carry.usage`.

## Alerts added in P2

amber: truncation rate (median over 10 lines > 0.2); eval finished < 0.98 (any opponent, latest eval); Elo
regression (the last 2 snapshots each below the best earlier one by > 2 combined SE); forgetting (latest snapshot's
score < 0.45 vs one of the 4 most recent snapshots it played, >= 20 games). info: plateau (best of the last 5
snapshots within 1 combined SE of the earlier best); low PFSP entropy (< 0.5 x log #filled, >= 4 filled).

## Extending

New pages (compare): add `web/js/pages/<name>.js` exporting `title` and `render(ctx)` (may be async; ctx:
`run` = RunData with `metrics()`, `evals()`, `kept()`, `meta`, `elo`, `diags`, `evalTable`, `diag(u)`; `x` = x-axis
mapper; `state`; `resumeXs`; `evalXs`; `group` = crosshair group) and register it in `RUN_PAGES` in `web/js/app.js`. New data:
add a loader in `loaders.py` and an endpoint in `serve.py` (`Handler._api`). New alert rules: a pure function in
`alerts.py` called from `evaluate`, thresholds in `THRESHOLDS`.

## Tests

`uv run pytest tests/unit/test_dash_loaders.py tests/unit/test_dash_alerts.py tests/unit/test_dash_serve.py` (synthetic
fixtures, no JAX); trainer diagnostics: `tests/unit/test_ppo_diag.py` (the split-vs-fused mock check is marked slow);
replays: `tests/unit/test_protocol_out.py` (protocol round trip through `oracle/lib/protocol.js` on oracle-generated
battles; needs node), `tests/unit/test_replays.py` (picking, retention, queries, a mock-env capture end to end),
`tests/unit/test_dash_replay_view.py` (the viewer's frame logic under node: active mons always have a species on
every frame and perspective, captions match the log; with `DASH_REPLAY_NPZ_DIR` (default `/tmp/rp_test/u20`) it also
walks real captured battles when present).
