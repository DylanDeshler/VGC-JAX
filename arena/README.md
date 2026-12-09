# arena: external-anchor Elo league on a local Showdown server

Fixed-rating anchor bots play Reg M-D (`gen9championsvgc2026regmd`, Bo1) on a **local** Pokémon Showdown server, so
the policy's Elo can be put on one scale across training runs (docs/design/13-training-dashboard.md, decision 3).
Nothing here ever connects to the public Showdown servers, the ladder or VGC Arena: the server binds 127.0.0.1 and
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
| `rate.py` | `python -m arena rate <spec>`: a checkpoint vs each anchor, BT fit with the anchors fixed |
| `tools/` | `gen_views.js` (oracle battles: logs, requests, snapshots, legal pairs), `diff_obs.py` (observation differential validation), `belief_parity.py` (Bo1 belief parity), `probe_belief_compile.py` (belief step compile cost), `build_probe_pool.py` (`teams/probe_v1.jsonl`: Illusion / extender / Greninja-Bond sheets), `make_fixture.py` (unit-test fixture) |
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
python -m arena rate run:runs/pilot/ppo@5000 --games 20      # params_5000.msgpack + config.json of the run
python -m arena rate run:runs/pilot/ppo                       # its latest params_*.msgpack (run dir, then elo/)
python -m arena rate random:64x2:s0 --games 20                # a randomly initialised Bo1 policy
python -m arena match run:runs/pilot/ppo@5000 pikapro-sh --games 10
python -m arena rate run:runs/pilot/ppo@5000 --fit-only       # refit from results.jsonl, no games
```

`rate` plays the checkpoint against each of `--anchors` (default pikapro-random, pokeenv-mbp, pikapro-mbp,
pikapro-sh) for `--games` games (half per seat, fixed pool team pairs), appends the rows to `--out`
(`results.jsonl`), and fits the checkpoint with every anchor held at its `anchor_ratings.json` rating
(`elo.fit_with_fixed`; all its games in the file, or `--session-only`). The player identity is
`ckpt:<run dir name>/<update>`. The checkpoint's process runs under `scripts/memguard.sh` (`ARENA_MEM_CAP_GB`,
default 10; it peaks at about 5 GB while compiling the Bo1 belief step) and compiles `observe`, the reveal fold, the
belief step (fastcalc's event chain, action speed, the belief maths: 7.7 s lower + 22 s compile, 4.2 GB on CPU) and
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
Bo1 checkpoints get the trainer's belief: `policy/belief.py` runs `vgcjax/agent/tracker.py` belief_step exactly as
train/envs.py RealEnv does (fast=True, fallback=False, the run's belief_taken / dealt / speed budgets) at every
`|request|` (wait included) on the public board `Tracker.board` rebuilds (own side exact from the request and the
uploaded team; opponent public state, hidden fields left to belief_step's public_board) and the PublicEvents in
between: reveals plus damage-taken / damage-dealt / speed-order likelihoods. A `<spec>+reveals` player keeps the
earlier reveals-only belief (comparison runs); the runner prints a per-game `belief_summary` line to stderr.

**Differential validation** (`tools/diff_obs.py` on `tools/gen_views.js` battles, the pinned PS, uniform-random legal
choices). At every decision of each side, the tracker's observation (fed that side's view of the protocol and its
request) is compared with the engine's `observe` of `from_ps_snapshot` of PS's omniscient state, under the
observation contract of docs/design/08-rl-interface.md §4.4 (per-observer duration counters, details species,
Illusion). Two sets of 200 battles: md_v1 (seed 11) and probe (seed 12, `--pool md_v1 --focus probe_v1`: p1 always
brings a sheet with Zoroark-Hisui / a weather rock / Terrain Extender / Light Clay / Greninja-Bond; 61 battles with
Illusion, 34 with a `|replace|`, 16 with a screen past its base duration, 12 with Greninja-Bond).

| set | decisions | exactly equal (anchors tracker -> this one) | masks vs PS acceptance | reducer vs protocol.js |
|---|---|---|---|---|
| md_v1 | 4852 | 4754 -> 4820 | 4452 / 4452 | 48112 records, 0 bad |
| probe | 5093 | 3783 -> 4841 | 4693 / 4693 | 51532 records, 0 bad |

What remains is information the client cannot have, or a gap of the reference:

| field | decisions (md / probe) | why |
|---|---|---|
| masks_slot / meta must_act | 31+31 / 91+91 | reference gap: `from_ps_snapshot` imports no volatiles (choice lock, recharge, encore), so its mask is too wide; the tracker's masks equal PS acceptance |
| opponent mon rows (hp, slot, active turns, last move, fainted, ...) and sheet revealed / brought | 0 / at most 122 (Illusion battles: 1371 of 1493 decisions exact) | hidden information under Illusion: a disguised Zoroark that leaves the field unrevealed (the engine hides the benched disguised mon and shows the real teammate again; the client cannot tell it was a disguise), a Zoroark disguised again after it was revealed, and an Illusion copying the active ally where the client guesses the newcomer is the disguise |
| own stats | 0 / 47 | engine leak: an own Ditto transformed into an opponent shows the opponent's hidden stats (PS requests show the untransformed stats) |
| own pp | 1 / 4 to 8 | PP tracked from the protocol for benched mons (Pressure is counted once shown) |
| weather turns | 0 / 2 | reference gap: Trick moved the Damp Rock off the setter, so `from_ps_snapshot` cannot tell the rain was extended |
| side mega_used | 0 / 2 | reference fill-in: a Ditto transformed into a Mega forme reads as a Mega |

The hidden-trap decision: a `maybeTrapped` request masks switches, as the engine masks a hidden trap (in these
battles every maybeTrapped request was a real trap). Not validated by the differential test: the effect-id space of
event records (the reference events are the tracker's own encoding mapped to true refs; names round-trip through
`harness/events.py` engine_events, but where a name exists in several spaces, e.g. `protect` as a move and a
condition, the space follows PS's printed prefix), and open-sheet play (no `|showteam|` in oracle battles).
`tests/unit/test_arena_policy.py` pins the reducer, masks and observation on a fixture of 14 of these battles
(including extended screens, Greninja-Bond and ended Illusions).

**Bo1 belief parity** (`tools/belief_parity.py`, same battles). At every decision point of each side, the client's
chain (belief_step on `Tracker.board`s, belief from the `|poke|` species) is compared with a reference chain run
on the engine states of PS's snapshots (`from_ps_snapshot`, the PublicEvents ring with true refs; belief from the
apparent sheet species as train/envs.py). md_v1: 5370 / 5370 steps identical (skeleton posteriors and SP marginals
within 1e-5); probe: 5564 / 5622 (the rest in Illusion and transformed-Ditto battles, where the boards differ as
above). The likelihoods moved the belief beyond the reveals at 2616 / 2731 steps; a dropped update (Belief.overflow,
the trainer's 1/1/1 budget, sticky per battle) is flagged at 40 % of steps in both chains. Neither chain has
volatiles (`from_ps_snapshot` imports none), which the trainer's engine states have. Sharpness over the opponent's
revealed slots (md_v1; client = reference to 3 decimals):

| turn | 1 | 3 | 5 | 8 | 12 | 20 |
|---|---|---|---|---|---|---|
| skeleton entropy, belief_step | 1.905 | 1.462 | 1.329 | 1.180 | 1.019 | 0.722 |
| skeleton entropy, reveals only | 1.909 | 1.473 | 1.343 | 1.208 | 1.059 | 0.792 |
| mean SP std, belief_step | 7.15 | 7.12 | 7.05 | 7.00 | 6.87 | 6.89 |
| mean SP std, reveals only | 7.17 | 7.20 | 7.18 | 7.21 | 7.15 | 7.86 |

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

**Belief games** (10 games per anchor per player, pool md_v1, local server; 0 invalid / unavailable / fallbacks /
mask mismatches / unknown lines in all 160 games). `mock_run/150` is a fresh `pilot_ppo.py --recipe=mock`
(150 updates, Bo1); the mock env never updates its belief, so this checkpoint never trained with likelihood updates.

| player | Elo | SE | vs pikapro-random / pokeenv-mbp / pikapro-mbp / pikapro-sh | final skeleton entropy | final SP std | overflow |
|---|---|---|---|---|---|---|
| ckpt:random-d64x2-s0 (belief_step) | 1082 | 78 | 0.6 / 0.2 / 0.1 / 0.0 | 1.73 | 7.19 | 0.41 |
| ckpt:random-d64x2-s0+reveals | 919 | 92 | 0.5 / 0.0 / 0.0 / 0.0 | 1.64 | 7.18 | 0 |
| ckpt:mock_run/150 (belief_step) | 1395 | 65 | 0.8 / 0.5 / 0.7 / 0.0 | 1.61 | 6.87 | 0.47 |
| ckpt:mock_run/150+reveals | 1468 | 65 | 0.9 / 0.6 / 0.5 / 0.3 | 1.65 | 7.23 | 0 |

The Elo differences are within the standard errors. In a game of 5 to 7 turns the likelihoods mostly narrow the SP
marginals; the skeleton entropy is about the same as with reveals only.

## What remains

- **Phase 3: VGC-Bench BC checkpoint** as a stronger anchor (its own venv with torch, port of its player).
- **Trainer integration:** every eval already saves `{out_dir}/elo/params_<u>.msgpack` (train/elo.py EloBook), which
  `run:<out_dir>@<u>` finds. The hook: after `evaluate(u)` in train/pilot_ppo.py, launch
  `python -m arena rate run:<out_dir>@<u> --games N --out <out_dir>/arena_results.jsonl` as a background subprocess
  (keeps websockets and a second JAX client out of the trainer; at most one at a time, skipped while the previous one
  runs) and, when it finishes, log `eval/anchored_elo` / `eval/anchored_elo_se` (and the problem counts) to
  train_log.jsonl next to `eval/elo`. Needs on the training host: Node, the `ps-server` copy, the three venvs
  (pikapro, pokeenv, policy) and a running `arena.server`; a CPU core per side; ~0.5-1 s per game (80 games per
  eval at the default four anchors x 20 is about a minute); the policy runner on CPU (`JAX_PLATFORMS=cpu`, set by
  the runner) so it never competes for the GPU.
