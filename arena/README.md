# arena: external-anchor Elo league on a local Showdown server

Fixed-rating anchor bots play Reg M-D (`gen9championsvgc2026regmd`, Bo1) on a **local** Pokémon Showdown server, so
the policy's Elo can be put on one scale across training runs (docs/design/13-training-dashboard.md, decision 3).
Nothing here ever connects to the public Showdown servers, the public ladder or VGC Arena: the server binds 127.0.0.1 and
every client is pointed at it explicitly.

## Layout

| file | what |
|---|---|
| `server.py` | start / stop / health-check a local PS server run from a copy of the pinned `oracle/ps` tree (dd7a835) |
| `anchors.py` | anchor registry, match runner (`play_match`): two anchors, N sequential games, seats swapped per team pair |
| `runners/` | per-library runner scripts executed inside the anchors' own venvs (contract in `runners/common.py`) |
| `results.py` | `results.jsonl` schema 1 (one row per game), merge of both sides' reports, BT game extraction |
| `elo.py` | Bradley-Terry fit with fixed players: `fit(games, fixed)`, `fit_with_fixed(games, anchors)` |
| `calibrate.py` | anchor round robin + fit with pikapro-random fixed at 1000 -> `anchor_ratings.json` |
| `build_teams.py`, `teams/` | the fixed team pools (packed teams only, no personal data) |
| `results.jsonl`, `anchor_ratings.json` | the calibration record and its fit |
| `policy/` | phase 2, our policy's client: `protocol.py` (port of `oracle/lib/protocol.js`), `masks.py` (request -> masks, port of `player.js` legalOptions), `tracker.py` (public info -> the State fields `observe` reads), `agent.py` (checkpoint / random policy, Bo1 belief) |
| `runners/policy_runner.py` | the checkpoint runner (venv `arena-venvs/policy`: project deps + pikapro), same contract as the anchors' |
| `rate.py` | `python -m arena rate <spec>`: a checkpoint vs adaptively chosen ladder references, BT fit with the ladder fixed |
| `ladder.py`, `ladder.json` | the reference ladder (anchors + frozen checkpoint rungs, fixed ratings, versioned), `promote`, `ladder [--check]` |
| `ladder_smoke.json`, `results_ladder_smoke.jsonl` | the ladder smoke record (a mock checkpoint promoted as a rung) |
| `../train/arena_hook.py` | the trainer's background rating (`pilot_ppo.py --arena_every`) |
| `tools/` | `gen_views.js` (oracle battles: logs, requests, snapshots, legal pairs), `diff_obs.py` (differential validation), `make_fixture.py` (unit-test fixture) |
| `results_smoke.jsonl` | phase 2 smoke record (random and mock-trained policies vs anchors) |

## Setup

The anchors run in their own venvs outside the project env (they are not in `pyproject.toml`). From the workspace
directory that holds `vgc-jax/`:

```sh
uv venv -p 3.12 arena-venvs/pikapro
VIRTUAL_ENV=$PWD/arena-venvs/pikapro uv pip install -r vgc-jax/arena/requirements-pikapro.txt
uv venv -p 3.12 arena-venvs/pokeenv
VIRTUAL_ENV=$PWD/arena-venvs/pokeenv uv pip install -r vgc-jax/arena/requirements-pokeenv.txt
```

For checkpoints (phase 2), a third venv with the project's runtime deps and pikapro's client:

```sh
uv venv -p 3.12 arena-venvs/policy
VIRTUAL_ENV=$PWD/arena-venvs/policy uv pip install -r vgc-jax/arena/requirements-policy.txt
```

`ARENA_VENVS` overrides the venv directory. Node (>= 22; tested with 26) runs the server.

## Server

```sh
python -m arena.server start      # first use: rsync oracle/ps -> ../ps-server (no .git), append the arena config block
python -m arena.server status
python -m arena.server stop
```

Defaults: port 8791, tree `../ps-server` (`ARENA_PS_TREE`), source `oracle/ps` or the main checkout's
(`ARENA_PS_SOURCE`). The server runs `node pokemon-showdown start --skip-build --no-security <port>` from the copy:
`--skip-build` keeps the pinned `dist/`, `--no-security` lets bots take any name without a login server. The copy's
`config/config.js` gets: bind 127.0.0.1, no throttle / IP checks, no backdoor, no join / battle reports. `oracle/ps`
itself is never written to. Log: `../ps-server/logs/arena-<port>.log`.

## Anchors

| name | library | policy | notes |
|---|---|---|---|
| `pikapro-random` | pikapro 0.3.0 | random | uniform over pikapro's action table; **the fixed anchor (1000)** |
| `pikapro-mbp` | pikapro 0.3.0 | max_base_power | Champions data (PS 7aa073f), Mega Evolves |
| `pikapro-sh` | pikapro 0.3.0 | simple_heuristics | Champions data, Mega Evolves |
| `pokeenv-random` | poke-env 0.17.0 | RandomPlayer | random over all orders (Megas included) |
| `pokeenv-mbp` | poke-env 0.17.0 | MaxBasePowerPlayer | plain gen9 data, never Mega Evolves |
| `pokeenv-sh` | poke-env 0.17.0 | SimpleHeuristicsPlayer | plain gen9 data, never Mega Evolves |

Both libraries are MIT. A player identity is `name@<library version>`: a library bump makes a new player that must
be recalibrated. pikapro's SessionHandler rebuilds the battle from the room's protocol; its `unknown_lines`, and
both libraries' `[Invalid choice]` / `[Unavailable choice]` counts and the poke-env runner's `fallbacks` (its own
choice code raised) are recorded per game, so a data mismatch with the dd7a835 server shows up in the results.

```sh
python -m arena.anchors list
python -m arena.anchors match pikapro-sh pokeenv-random --games 6 --work /tmp/arena-smoke   # logs under --work
```

A match of N games is two blocks: B accepts and A challenges `ceil(N/2)` times (the challenger is p1), then the
reverse on the same team pairs. Team pairs (two distinct pool teams per game) are drawn deterministically from the
players, pool and `--seed`. One battle at a time.

## Teams

`python -I arena/build_teams.py` (reads raw data; run with `-I`) writes:

- `teams/mc_v1.jsonl`: the 48 most-appearing distinct Reg M-C sheets of `data/teams/real_sheets_mc_v1.jsonl` (all
  3211 of those sheets are also M-D legal under dd7a835);
- `teams/md_v1.jsonl` (default pool): the 48 Reg M-D Bo3 open team sheets (2026-12 replays) used by the most distinct
  players (at least 2; deduplicated up to slot order / gender / nature / SP). Open sheets carry no stat points; each
  set takes the most common spread of the same species + nature (else species) in the M-C pool, else none (58 of 288
  sets, species new in M-D, have 0 SP).

Rows are `{"id", "packed", "source", "n"}`; player names, ratings and replay ids are dropped and nicknames removed.
All 96 teams pass `PS_ROOT=../ps-server node tools/datagen/teams/validate.js --format gen9championsvgc2026regmd`.

## Calibration

```sh
python -m arena.calibrate --games-per-pair 50          # all 15 pairs, 50 games per ordered pair (seat)
python -m arena.calibrate --fit-only                    # refit results.jsonl
```

All calibration rounds accumulate in `results.jsonl`; the fit uses every ok anchor-vs-anchor game, with
`pikapro-random@0.3.0` fixed at 1000 (Elo units, 400 log10 odds, weak Gaussian prior sigma 1000, SE from the inverse
penalised Hessian). Games are fast (~20 games/s on the Mac, both bots and the server on one core each).

Current fit (1500 games, 50 per ordered pair, pool md_v1, 0 invalid / unavailable / fallback / unknown lines):

| anchor | Elo | SE | score |
|---|---|---|---|
| pikapro-sh@0.3.0 | 1681 | 37 | 0.84 |
| pokeenv-sh@0.17.0 | 1599 | 36 | 0.76 |
| pikapro-mbp@0.3.0 | 1477 | 34 | 0.62 |
| pokeenv-mbp@0.17.0 | 1363 | 32 | 0.49 |
| pokeenv-random@0.17.0 | 1040 | 29 | 0.17 |
| pikapro-random@0.3.0 | 1000 | fixed | 0.13 |

Rating a new player against the anchors: play it against several anchors (spanning its strength), then
`elo.fit_with_fixed(results.bt_games(rows), calibrate.load_anchor_ratings())` holds every anchor at its calibrated
rating. The anchors' own SEs are not propagated.

## Phase 2: rating a policy checkpoint

```sh
python -m arena rate run:runs/pilot/ppo@5000                  # adaptive, against the ladder (next section)
python -m arena rate run:runs/pilot/ppo                       # its latest params_*.msgpack (run dir, then elo/)
python -m arena rate random:64x2:s0 --games 40                # a randomly initialised Bo1 policy
python -m arena rate run:runs/pilot/ppo@5000 --anchors pikapro-random pikapro-sh --games 20   # fixed opponents
python -m arena match run:runs/pilot/ppo@5000 pikapro-sh --games 10
python -m arena rate run:runs/pilot/ppo@5000 --fit-only       # refit from results.jsonl, no games
```

`rate` plays the checkpoint against references of the ladder (`ladder.json`: the anchors plus promoted checkpoints),
choosing them adaptively (see "Reference ladder"), appends the rows to `--out` (`results.jsonl`), and fits the
checkpoint with every ladder rating held fixed (`elo.fit_with_fixed`; all its games in the file, or `--session-only`).
With `--anchors` / `--opponents` it plays `--games` games against each listed opponent instead (the phase 2
behaviour). The player identity is `ckpt:<run dir name>/<update>`. The checkpoint's process runs under
`scripts/memguard.sh` on macOS (`ARENA_MEM_CAP_GB`, default 10; it peaks at about 0.6 GB; elsewhere only with
`ARENA_MEMGUARD=1`, the guard is macOS-only) and compiles only `observe`, the reveal fold, the belief reveal update and
the policy forward pass, never the engine step.

**How a decision is made** (`runners/policy_runner.py`): pikapro's `ShowdownClient` (login, challenges, request ids,
stale / invalid choice handling) feeds every room line to `policy/tracker.py`, which rebuilds from public information
the State fields `vgcjax/env/obs.py` reads: own side from the `|request|` JSON and the uploaded team (natures, SPs),
opponent from team preview `|poke|` lines, `|showteam|` and the protocol (brought mons in order of appearance: the
engine's brought index is hidden and `observe` is invariant to it), field / side conditions with their remaining
turns, the last 16 PublicEvents (`policy/protocol.py`, records encoded as the engine's i16 records) and the Bo1
reveals folded by the engine's own `vgcjax/battle/revealed.py`. `observe` then runs unchanged. The request masks
(`policy/masks.py`) feed the Obs; before sending, their legal joint actions (via `vgcjax/interop/ps_choice.py`
`to_ps_choice`) are compared with `player.js` legalOptions of the same request (`mask_mismatch`); a mismatch with an
illegal pick, an illegal pick, an exception or a rejected choice sends a random legal choice instead (`fallbacks`).
Bo1 checkpoints get their belief (`vgcjax/agent/belief.py`) from the set priors plus every public reveal.

**Differential validation** (`tools/diff_obs.py` on `tools/gen_views.js` battles: oracle battles on the md_v1 pool,
the pinned PS, uniform-random legal choices). At every decision of each side, the tracker's observation (fed that
side's view of the protocol and its request) is compared with the engine's `observe` of `from_ps_snapshot` of PS's
omniscient state. 200 battles (seed 11), 4852 decisions: 4641 exactly equal; the reducer equals protocol.js on all
48112 records; the request masks equal PS's acceptance-enumerated legal pairs (`support.js` legalForBattle) at 4451
of 4452 decisions. Every remaining difference is information the client cannot have, or a gap of the reference:

| field | decisions | why |
|---|---|---|
| sheet / mon species (opponent) | 114 / 81 | Greninja-Bond: PS shows "Greninja" at team preview and switch-in (hidden ability forme) |
| side auroraveil turns (opponent) | 69 | an unrevealed Light Clay: 8 turns, the client assumes 5 (the engine's observation leaks the duration) |
| masks_slot / meta must_act | 32 / 31 | reference gap: `from_ps_snapshot` imports no volatiles (choice lock, recharge, encore), so the reference mask is too wide; the tracker's masks equal PS acceptance in 31 of the 32 |
| masks vs PS acceptance | 1 | a real hidden trap (Gengar-Mega's Shadow Tag): the request says `maybeTrapped`, the client offers switches as `player.js` does; PS answers `[Unavailable choice]` and an updated request |
| own pp | 1 | a benched mon's PP tracked from the protocol is one off (unexplained, 1 of 4852) |

The reference also needed two fill-ins `from_ps_snapshot` lacks (side conditions from the snapshot JSON, `mega_used`
from a side's Mega forme). Not validated by the differential test: the effect-id space of event records (the
reference events are the tracker's own encoding mapped to true refs; names round-trip through
`harness/events.py` engine_events, but where a name exists in several spaces, e.g. `protect` as a move and a
condition, the space follows PS's printed prefix, which matches the engine's emit sites that mirror PS's effect type
and is unverified elsewhere), open-sheet play (no `|showteam|` in oracle battles: anchors never accept OTS), Illusion,
Pressure's extra PP. `tests/unit/test_arena_policy.py` pins the reducer, masks and observation on a fixture of these
battles.

**Smoke record** (`results_smoke.jsonl`, pool md_v1, 20 games per anchor per run, 0 invalid / unavailable /
fallbacks / unknown lines; 9 mask mismatches in the first random run, before the `maybeTrapped` / Struggle switch fix,
none since):

| player | Elo | SE | games | vs pikapro-random / pokeenv-mbp / pikapro-mbp / pikapro-sh |
|---|---|---|---|---|
| ckpt:random-d64x2-s0 (random init, Bo1) | 984 | 43 | 160 | 0.45 / 0.12 / 0.07 / 0.00 |
| ckpt:mock_run/150 (`pilot_ppo.py --recipe=mock`, 150 updates) | 1420 | 46 | 80 | 0.95 / 0.60 / 0.35 / 0.20 |

The mock env's per-player observation has exactly the real engine's shapes and dtypes (checked with `eval_shape`), so
the mock checkpoint loads into the real-obs model; its training dynamics are not the game's (it learned "hit live foes
with high-power moves", which already beats the random and max-base-power anchors).

## Reference ladder

Elo is informative only where expected scores are roughly 10-90 %. The anchors span 1000-1681; a policy that beats
all of them ~100 % gets a prior-dominated rating with a huge SE. The ladder (`ladder.py`, `ladder.json`) adds frozen
policy checkpoints ("rungs") as references above the anchors. **Every ladder rating is fixed**: a rung's rating is fit
once, with all existing ladder ratings held fixed, and then never moves, so numbers reported against an older ladder
version stay valid and adding a rung needs only its own match set.

```sh
python -m arena ladder                                   # players, ratings, SE, games, provenance, version
python -m arena ladder --check [--results a.jsonl ...]   # free refit of all ladder games; ALARM if a drift > 2 SE
python -m arena ladder init [--force]                    # rebuild ladder.json from anchor_ratings.json (rev 0)
python -m arena rate run:runs/x@4000                     # adaptive rating against the ladder
python -m arena promote run:runs/x@4000                  # freeze it, play the nearest references, add it as a rung
```

**File** (`ladder.json`, schema 1; `--ladder` or env `ARENA_LADDER` selects another file):

```json
{"schema": 1, "rev": 1, "origin": {"pikapro-random@0.3.0": 1000.0}, "format": "gen9championsvgc2026regmd",
 "ps": "dd7a835", "pool": "md_v1", "created": "...",
 "players": {
  "pikapro-sh@0.3.0": {"kind": "anchor", "anchor": "pikapro-sh", "version": "pikapro==0.3.0", "elo": 1681.0,
                       "se": 37.3, "games": 500, "added": "...", "source": "anchor_ratings.json <ts>"},
  "ckpt:mock_a-u150-060a4d72/150": {"kind": "ckpt", "store_dir": "mock_a-u150-060a4d72", "update": 150,
                       "run_id": "mock_a", "run_dir": "/abs/path/runs/ladder_smoke/mock_a",
                       "config_sha256": "...", "params_sha256": "...", "elo": 1377.8, "se": 31.1, "games": 160,
                       "vs": {"pikapro-mbp@0.3.0": {"games": 40, "score": 0.425}, "...": {}},
                       "added": "...", "ladder_version": "r0-d7a056c9", "results": "arena/results_ladder_smoke.jsonl",
                       "forced": false}}}
```

The **ladder version** is `r<rev>-<first 8 hex of sha256 of the canonical JSON>`. Every results row played against
the ladder carries it (row key `ladder`), and `rate` / `promote` / the trainer report ratings with it. The committed
`ladder.json` is the anchors only (rev 0, `r0-d7a056c9`); `ladder_smoke.json` is the smoke ladder below.

**Store.** A rung's checkpoint is copied into an arena-managed store (env `ARENA_LADDER_STORE`, default
`<workspace>/arena-ladder-store`, next to `arena-venvs` and `ps-server`), one directory `<run>-u<update>-<sha8>` with
`config.json`, `params_<u>.msgpack` and `provenance.json`. The params sha256 is checked before every game, so a rung
cannot change under the ladder (a training run that overwrites its `params_<u>` does not affect it). The rung is played
as `run:<store>/<dir>@<u>`; its player identity is `ckpt:<dir>/<u>`. A machine that uses a ladder with rungs needs
the store directories too (they are outside git: `*.msgpack` is ignored).

**Adaptive rating** (`rate`, default): rounds of `--batch` games (10; half per seat, fixed pool team pairs) against
one reference at a time. The opponent is chosen from the current estimate (`ladder.select_opponent`): among the
references whose expected score lies in `--band` (0.1-0.9), the one with the most information per game, p(1-p)
divided by (1 + games already played against it / batch), so the rating spreads over the two or three nearest
references. With no reference in the band, the nearest one. The first round starts at `--estimate` (the trainer
passes the previous anchored rating) or the ladder median. After each round the player is refit with the whole ladder
fixed over all its games in `--out`. Stops at SE <= `--se-target` (40), at `--games` session games (100), or when no
reference is in the band and the nearest already has two rounds. The report lists rating +- SE, the stop reason,
score and games per opponent, client problem counts, a warning when the rating is above the top rung ("rating
extrapolated; promote a new reference") and, if the player qualifies, the `arena promote` command.

**Promotion rules** (`ladder.promotion_check`, defaults; all configurable on `promote`):

- pooled score against the `--k` (2) references nearest its rating is within `--band` (0.40-0.90): the rating is
  anchored by references it neither crushes nor loses to;
- SE <= `--max-se` (60) and at least `--min-gap` (25) Elo from every existing reference (no redundant rungs);
- `rate` *offers* promotion only when, in addition, the rating is within 150 Elo of the top rung or above it (rungs are
  wanted where the ladder runs out).

`promote <spec>` freezes the checkpoint into the store, plays its frozen copy against the `--refs` (4) references
nearest its estimate (the original spec's fit from `--out`, else `--estimate`, else the ladder median), `--games` (40)
each, both seats; games the frozen copy already has against a reference count, so a rerun with other thresholds plays
nothing new. It fits the rung with all ladder ratings fixed and, if the check passes (or with `--force`, recorded as
`forced`), adds it (rev + 1). `--dry-run` checks without games or changes.

**Consistency check** (`ladder --check`): every ok game between ladder players in the given results files is refit
with only the origin (pikapro-random at 1000) fixed; drift = free - fixed, z = drift / free SE. Exit 3 and `ALARM`
if any |z| > 2 (a fixed rating no longer matches what the games say: recalibrate rather than silently move it).

**Trainer hook** (`train/arena_hook.py`, `train/pilot_ppo.py --arena_every=N --arena_games=G [--arena_ladder=...]
[--arena_port=8791]`): every N-th evaluation, after `evaluate(u)` has saved `{out_dir}/elo/params_<u>.msgpack` and
written its diag file, the trainer launches `python -m arena rate run:<out_dir>@<u> --games G --out
<out_dir>/arena/results.jsonl --json-out <out_dir>/arena/rate_<u>.json [--estimate <previous anchored Elo>]` as a
background subprocess (own session, `JAX_PLATFORMS=cpu`, no visible GPU, log `<out_dir>/arena/rate_<u>.log`). At most
one runs at a time; an eval that comes while one runs is skipped (printed). Each update polls it without blocking; at
the end of training the trainer waits up to 30 min for a running one. Missing venvs / no server / no arena package:
one warning per reason, then skipped (re-checked at the next eligible eval). A failed rating prints the log tail.
When a rating finishes, one line goes to `train_log.jsonl` (with the usual ts / session / wall_hours) and the same
`eval/*` fields into `diagnostics/diag_<u>.json` (`eval`; the full result under `arena`). **Log fields** (for the
dashboard):

| field | meaning |
|---|---|
| `update` | the rated snapshot's update (the line arrives after later training lines: key by update) |
| `eval/anchored_elo`, `eval/anchored_elo_se` | rating and SE on the ladder scale |
| `eval/anchored_ladder` | ladder version (`r<rev>-<hash>`) the rating refers to |
| `eval/anchored_games` | games behind the fit (all of this player's games in the run's arena results) |
| `eval/anchored_extrapolated` | 1 if above the top rung (promote a new reference) |
| `eval/anchored_promotable` | 1 if it qualifies (and is offered) as a new rung |
| `eval/anchored_vs/<player>/score`, `.../games` | score and games against each reference |
| `eval/anchored_problems/<k>` | session problem counts: invalid, unavailable, fallbacks, mask_mismatch, unknown_lines, decisions, not_ok |
| `eval/anchored_seconds` | wall time of the rating |
| `arena/logged_at_update` | the trainer's update when the line was written |

**Ladder smoke record** (`ladder_smoke.json`, `results_ladder_smoke.jsonl`, pool md_v1, local server, 0 invalid /
unavailable / fallbacks / mask mismatches / unknown lines). `mock_a` = `pilot_ppo.py --recipe=mock`, 150 updates,
seed 0; `mock_b` = 300 updates, seed 1.

| step | ladder | player | Elo | SE | games | per opponent (score / games) |
|---|---|---|---|---|---|---|
| rate (budget 60) | r0 (anchors) | random:64x2:s0 | 992 | 51 | 60 | pikapro-mbp .30/10, pokeenv-mbp .20/10, pokeenv-random .35/20, pikapro-random .40/20 |
| rate (budget 80) | r0 | mock_a@150 | 1491 | 41 | 80 | pikapro-sh .35/20, pokeenv-sh .20/20, pikapro-mbp .55/20, pokeenv-mbp .70/20 |
| promote (40 per ref) | r0 | frozen mock_a@150 | 1378 | 31 | 160 | pikapro-sh .10/40, pokeenv-sh .25/40, pikapro-mbp .43/40, pokeenv-mbp .48/40 |
| rate (budget 60) | r0 | mock_b@250 | 1440 | 47 | 60 | pikapro-sh .20/10, pokeenv-sh .20/10, pikapro-mbp .50/20, pokeenv-mbp .60/20 |
| rate (budget 60) | r1 (+ rung) | mock_b@250 | 1475 | 49 | 55 | pikapro-sh .50/10, pokeenv-sh .30/10, pikapro-mbp .40/15, rung .70/10, pokeenv-mbp .50/10 |

- `rate` on mock_a did not offer promotion (score 0.375 against the two nearest references, and far below the top).
  `promote` with the default thresholds refused the frozen copy: score 0.45 against the two nearest is in the band,
  but it sits 15 Elo from pokeenv-mbp (min gap 25). It was promoted with `--min-gap 0` (the rerun played no new
  games), giving rung `ckpt:mock_a-u150-060a4d72/150` at 1377.8 and ladder `r1-50e4f5d0`. The run recorded
  `r1-1c2f587c`; the rung's `run_dir` was then made repo-relative, which changed the hash, and the rows were relabelled
  to match. `ladder --check` over all 1660 ladder games: every drift is within 0.14 SE.
- The same parameters rated 1491 +- 41 (80 games, as `ckpt:mock_a/150`) and 1378 +- 31 (160 games, as the frozen
  copy; different seeds, so different team pairs). The gap is about 2.2 combined SE. The phase 2 smoke's similar mock
  run got 1420 +- 46. A mock policy's results depend heavily on the team pair, so the binomial SE probably understates
  the real spread.
- **No SE gain for mock_b, as expected.** A rung inside the anchors' span (1378, between pokeenv-mbp and pikapro-mbp)
  adds no information the anchors don't already give: the SE depends on the games played and p(1-p), not on how
  many references there are. The ladder pays off when a player is above the top anchor. Simulated in
  `tests/unit/test_arena_ladder.py` (true 2050, 60-game budget): against the anchors alone the rating stops after 30
  games at 2201 +- 166, extrapolated, with no reference in the band. After promoting a true-1900 checkpoint
  (fitted at 1898 +- 55), the rating is 2121 +- 59 over 60 games, with 50 of them against the rung (score 0.78).
- 5 of mock_b's 60 games on r1 were lost: memguard killed one policy runner when *system-wide* anonymous memory grew
  13.6 GB (other jobs on the machine; the runner itself peaked at 0.4 GB). The other side then waited out the block
  timeout. `play_block` now stops 30 s after one side exits.


## What remains

- **Bo1 belief likelihoods client-side.** The client's belief applies reveals only; the trainer's belief_step also
  folds damage-taken / damage-dealt / speed-order likelihoods computed on full engine boards (agent/fastcalc.py),
  which needs a public board rich enough for the calculator (volatiles, abilities, items, stat stages) and a compile
  of the fast calculator. Until then a Bo1 checkpoint plays with a blunter belief than it trained with.
- **Phase 3: VGC-Bench BC checkpoint** as a stronger anchor (its own venv with torch, port of its player).
- **Running on a training box** (GPU or CPU): Node >= 22; the `ps-server` copy (built `oracle/ps` rsynced, or
  `python -m arena.server start` copies it from a built `oracle/ps`); the three venvs (pikapro, pokeenv, policy; Setup
  above; `ARENA_VENVS`); `python -m arena.server start` once; the ladder file and, if it has rungs, the store
  directories (`ARENA_LADDER_STORE`). `scripts/memguard.sh` is macOS-only: on Linux the policy runner runs unguarded
  unless `ARENA_MEMGUARD=1` (it peaks at about 0.6 GB). Each rating uses a CPU core per side plus the server, about
  0.5-1 s per game (60 games about a minute), never the GPU.
