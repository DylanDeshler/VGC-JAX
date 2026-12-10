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
| `anchor_fit.py` | the ladder's anchor block as one joint fit of committed games: `ladder anchors [--check / --write]` |
| `runners/vgcbench_runner.py`, `setup_vgcbench.sh`, `requirements-vgcbench.txt` | the VGC-Bench BC anchor (own venv with torch; see "VGC-Bench BC anchor") |
| `ladder_v3/` | the VGC-Bench anchor's games: the r3 batch (`results_vgcbench.jsonl`) and the smoke |
| `elo.py` | Bradley-Terry fit with fixed players: `fit(games, fixed)`, `fit_with_fixed(games, anchors)` |
| `calibrate.py` | anchor round robin + fit with pikapro-random fixed at 1000 -> `anchor_ratings.json` |
| `build_teams.py`, `teams/` | the fixed team pools (packed teams only, no personal data) |
| `results.jsonl`, `anchor_ratings.json` | the calibration record and its fit |
| `policy/` | phase 2, our policy's client: `protocol.py` (port of `oracle/lib/protocol.js`), `masks.py` (request -> masks, port of `player.js` legalOptions), `tracker.py` (public info -> the State fields `observe` reads), `agent.py` (checkpoint / random policy, Bo1 belief) |
| `runners/policy_runner.py` | the checkpoint runner (venv `arena-venvs/policy`: project deps + pikapro), same contract as the anchors' |
| `rate.py` | `python -m arena rate <spec>`: a checkpoint vs adaptively chosen ladder references, BT fit with the ladder fixed |
| `ladder.py`, `ladder.json` | the reference ladder (anchors + frozen checkpoint rungs, fixed ratings, versioned), `promote`, `ladder [--check]`, the team-pair bootstrap SE |
| `pairings.py`, `pairings/` | fixed team-pair schedules (`md_v1-n64-s0.json`: the ladder's), part of the ladder version |
| `paired_smoke/` | the paired-schedule validation record (repeat ratings of one checkpoint on the same boards) |
| `ladder_smoke.json`, `results_ladder_smoke.jsonl` | the ladder smoke record (a mock checkpoint promoted as a rung) |
| `../train/arena_hook.py` | the trainer's background rating (`pilot_ppo.py --arena_every`) |
| `tools/` | `gen_views.js` (oracle battles: logs, requests, snapshots, legal pairs), `diff_obs.py` (observation differential validation), `belief_parity.py` (Bo1 belief parity), `probe_belief_compile.py` (belief step compile cost), `build_probe_pool.py` (`teams/probe_v1.jsonl`: Illusion / extender / Greninja-Bond sheets), `make_fixture.py` (unit-test fixture) |
| `play.py`, `runners/play_runner.py`, `tools/team_tool.js` | `python -m arena play`: battle a checkpoint yourself in the browser (see "Play the policy yourself") |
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
`config/config.js` gets: bind 127.0.0.1 (`start --bind 0.0.0.0` overrides it for that server process, via env
`ARENA_BIND`), no throttle / IP checks, no backdoor, no join / battle reports. `oracle/ps`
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
| `vgcbench-bc` | vgc-bench d79f953 + BC checkpoint (torch, SB3 2.8.0, poke-env fork) | samples the masked policy | on the ladder since r3 (see "VGC-Bench BC anchor") |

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
`scripts/memguard.sh` on macOS (`ARENA_MEM_CAP_GB`, default 10; it peaks at about 5 GB while compiling the Bo1 belief
step; elsewhere only with `ARENA_MEMGUARD=1`, the guard is macOS-only) and compiles `observe`, the reveal fold, the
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

## Reference ladder

Elo is informative only where expected scores are roughly 10-90 %. The anchors span 1000-1681; a policy that beats
all of them ~100 % gets a prior-dominated rating with a huge SE. The ladder (`ladder.py`, `ladder.json`) adds frozen
policy checkpoints ("rungs") as references above the anchors. **Every ladder rating is fixed**: a rung's rating is fit
once, with all existing ladder ratings held fixed, and then never moves, so numbers reported against an older ladder
version stay valid and adding a rung needs only its own match set.

```sh
python -m arena ladder                                   # players, ratings, SE, games, provenance, version
python -m arena ladder --check [--results a.jsonl ...]   # free refit of all ladder games; ALARM if a drift > 2 SE
python -m arena ladder init [--force] [--ratings f]      # rebuild ladder.json from anchor_ratings.json
python -m arena ladder pairings [--n 64] [--seed 0]      # write a team-pair schedule, attach it (rev + 1)
python -m arena rate run:runs/x@4000                     # adaptive rating against the ladder
python -m arena promote run:runs/x@4000                  # freeze it, play the nearest references, add it as a rung
```

**File** (`ladder.json`, schema 1; `--ladder` or env `ARENA_LADDER` selects another file):

```json
{"schema": 1, "rev": 1, "origin": {"pikapro-random@0.3.0": 1000.0}, "format": "gen9championsvgc2026regmd",
 "ps": "dd7a835", "pool": "md_v1", "created": "...",
 "pairings": {"file": "pairings/md_v1-n64-s0.json", "sha256": "...", "id": "md_v1-n64-s0-1d8e3b98"},
 "players": {
  "pikapro-sh@0.3.0": {"kind": "anchor", "anchor": "pikapro-sh", "version": "pikapro==0.3.0", "elo": 1681.0,
                       "se": 37.3, "games": 500, "added": "...", "source": "anchor_ratings.json <ts>"},
  "ckpt:mock_a-u150-060a4d72/150": {"kind": "ckpt", "store_dir": "mock_a-u150-060a4d72", "update": 150,
                       "run_id": "mock_a", "run_dir": "/abs/path/runs/ladder_smoke/mock_a",
                       "config_sha256": "...", "params_sha256": "...", "elo": 1377.8, "se": 31.1,
                       "se_boot": 33.9, "games": 160,
                       "vs": {"pikapro-mbp@0.3.0": {"games": 40, "score": 0.425}, "...": {}},
                       "added": "...", "ladder_version": "r0-d7a056c9", "results": "arena/results_ladder_smoke.jsonl",
                       "forced": false}}}
```

The **ladder version** is `r<rev>-<first 8 hex of sha256 of the canonical JSON>` (the JSON holds the schedule's
sha256, so the schedule is part of the version). Every results row played against the ladder carries it (row key
`ladder`), and `rate` / `promote` / the trainer report ratings with it. The committed `ladder.json` is the anchors
plus the schedule `md_v1-n64-s0` (rev 1, `r1-1591e93b`; rev 0, `r0-d7a056c9`, was the anchors alone, random pairs);
`ladder_smoke.json` is the smoke ladder below (no schedule: it keeps the old random pairs).

**Team-pair schedule** (`pairings.py`). A rating that draws its own random team pairs mixes the player's strength
with how kind its pairs were: the same parameters rated 1491 +- 41 and 1378 +- 31 on two draws (smoke record
below). The ladder therefore names one fixed schedule: 64 ordered pairs (team_a, team_b) of distinct md_v1 teams, no
unordered pair twice, drawn with seed 0 (`ladder pairings --n --seed` writes another; a file never changes, its
sha256 is checked on load). Each pair is played in both seats: game 1 the reference is p1 with team_a and the player
p2 with team_b, game 2 the player is p1 with team_a and the reference p2 with team_b (the same board, players
swapped; this also cancels a board that favours one side: in the first test game team_b won both seats). Against a
given reference every rating (`rate` adaptive or `--anchors`, `promote`, the trainer hook, re-rates) plays the
schedule's next pairs that this player has not yet played against it in `--out`, in schedule order: a round of
`--batch` 10 games is 5 pairs x 2 seats, and two ratings with the same number of games against a reference saw
exactly the same boards. After all 64 the order repeats. Rows record `pairing` (the schedule id) and `pair` (its
index). `calibrate --paired --results <new> --out <new>` plays the anchor round robin on the schedule (fit on
scheduled games only); applying it is `ladder init --force --ratings <new>` (a new revision). **The calibrated anchor
ratings are unchanged**: they come from the anchor-vs-anchor games of `results.jsonl`, played on the old random pairs
(500 games per anchor, so their pair-mix noise is smaller than a checkpoint rating's). The paired recalibration was
run once for comparison and **not applied** (`paired_smoke/results_calibrate_paired.jsonl`,
`paired_smoke/anchor_ratings_paired.json`: `--games-per-pair 64`, every anchor pair on all 64 pairs in both seats,
1920 games, 49 s): pikapro-sh 1681.0 -> 1682.7, pokeenv-sh 1598.8 -> 1554.2, pikapro-mbp 1476.5 -> 1468.0, pokeenv-mbp
1362.8 -> 1387.6, pokeenv-random 1040.0 -> 1014.6 (all within 0.94 combined SE; SEs 26-33). Applying it would move
the references and needs `ladder init --force --ratings arena/paired_smoke/anchor_ratings_paired.json` (rev 2), so
numbers reported on r1 would not carry over.

**Uncertainty: team-pair cluster bootstrap** (`ladder.fit_rating`, `ladder.bootstrap`). The analytic `se` (inverse
Hessian of the BT fit) treats games as independent; the two seat-games of a pair share a board and a policy's results
depend strongly on the board, so it understates the spread. `se_boot`: the player's games are grouped into clusters,
one per (reference, pair) (rows without a pair id, i.e. random-pair matches: the unordered pair of team ids; else the
game); the clusters are resampled with replacement (all references pooled, `--n-boot` 200, `--boot-seed` 0), each
resample refit with the whole ladder fixed (`elo.fit_one`, one Newton solve vectorised over the resamples, the same
penalised fit as `fit_with_fixed`), and `se_boot` is the std of the 200 ratings times sqrt(M / (M - 1)) (M clusters).
It costs about 1-5 ms per fit (80-160 games). `se_used = max(se_boot, se)` is what the stopping rule, the promotion
SE check and `eval/anchored_elo_se` use: the bootstrap, floored by the analytic SE because a player with no variation
in its outcomes (e.g. 10/10 wins against one reference) has `se_boot` = 0 while its rating is prior-dominated.
Simulated (`tests/unit/test_arena_ladder.py`, a planted N(0, 2) log-odds board effect shared by both seats, 3
references x 12 pairs): `se_boot` / empirical spread 1.0 +- 0.2, `se_boot` ~1.28 x `se`, 95 % coverage ~0.95 for the
bootstrap against ~0.88 for the analytic SE; with no board effect the two agree. On the old smoke games (random pairs,
clusters by team pair): mock_a@150 1491, se 41.3, se_boot 44.3; its frozen copy 1378, se 31.1, se_boot 33.9; mock_b@250
se 36.0 -> 40.9; random init se 51.4 -> 62.4.

**Store.** A rung's checkpoint is copied into an arena-managed store (env `ARENA_LADDER_STORE`, default
`<workspace>/arena-ladder-store`, next to `arena-venvs` and `ps-server`), one directory `<run>-u<update>-<sha8>` with
`config.json`, `params_<u>.msgpack` and `provenance.json`. The params sha256 is checked before every game, so a rung
cannot change under the ladder (a training run that overwrites its `params_<u>` does not affect it). The rung is played
as `run:<store>/<dir>@<u>`; its player identity is `ckpt:<dir>/<u>`. A machine that uses a ladder with rungs needs
the store directories too (they are outside git: `*.msgpack` is ignored).

**Adaptive rating** (`rate`, default): rounds of `--batch` games (10: the next 5 schedule pairs, both seats) against
one reference at a time. The opponent is chosen from the current estimate (`ladder.select_opponent`): among the
references whose expected score lies in `--band` (0.1-0.9), the one with the most information per game, p(1-p)
divided by (1 + games already played against it / batch), so the rating spreads over the two or three nearest
references. With no reference in the band, the nearest one. The first round starts at `--estimate` (the trainer
passes the previous anchored rating) or the ladder median. After each round the player is refit with the whole ladder
fixed over all its games in `--out`. Stops at `se_used` <= `--se-target` (40), at `--games` session games (100), or when no
reference is in the band and the nearest already has two rounds. The report lists rating +- SE, the stop reason,
score and games per opponent, client problem counts, a warning when the rating is above the top rung ("rating
extrapolated; promote a new reference") and, if the player qualifies, the `arena promote` command.

**Promotion rules** (`ladder.promotion_check`, defaults; all configurable on `promote`):

- pooled score against the `--k` (2) references nearest its rating is within `--band` (0.40-0.90): the rating is
  anchored by references it neither crushes nor loses to;
- `se_used` <= `--max-se` (60) and at least `--min-gap` (25) Elo from every existing reference (no redundant rungs);
- `rate` *offers* promotion only when, in addition, the rating is within 150 Elo of the top rung or above it (rungs are
  wanted where the ladder runs out).

`promote <spec>` freezes the checkpoint into the store, plays its frozen copy against the `--refs` (4) references
nearest its estimate (the original spec's fit from `--out`, else `--estimate`, else the ladder median), `--games` (40)
each (the schedule's next unplayed pairs, both seats); games the frozen copy already has against a reference count, so a rerun with other thresholds plays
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
| `eval/anchored_elo`, `eval/anchored_elo_se` | rating and SE on the ladder scale (SE = `se_used`: team-pair bootstrap, floored by the analytic SE) |
| `eval/anchored_elo_se_analytic`, `eval/anchored_elo_se_boot` | the analytic (independent games) SE and the raw bootstrap SE |
| `eval/anchored_pairs`, `eval/anchored_pairing` | team-pair clusters behind the fit; the schedule id |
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

**Paired-schedule record** (`paired_smoke/`, ladder `r1-1591e93b`, schedule `md_v1-n64-s0-1d8e3b98`, local server).
The same parameters, mock_a@150, rated four times: twice as the run's checkpoint (`ckpt:mock_a/150`) and twice as
its frozen store copy (`ckpt:mock_a-u150-060a4d72/150`), each into its own results file with `--anchors pikapro-sh
pokeenv-sh pikapro-mbp pokeenv-mbp --games 40` (pairs 0-19 against each reference, both seats: 160 games and 80
team-pair clusters per rating, every rating on exactly the same 160 boards; runner seeds differ per repeat). All 640
games ok, 0 unavailable / fallbacks / mask mismatches / unknown lines; one pokeenv-mbp game (rep1_orig, pair 14) had
370 invalid choices from the anchor ("You sent more choices than unfainted Pokemon").

| rating | Elo | se (analytic) | se_boot | vs pikapro-sh / pokeenv-sh / pikapro-mbp / pokeenv-mbp |
|---|---|---|---|---|
| rep1 checkpoint | 1471.7 | 29.4 | 30.6 | .40 / .28 / .42 / .60 |
| rep1 frozen copy | 1486.5 | 29.2 | 30.6 | .35 / .42 / .42 / .57 |
| rep2 checkpoint | 1431.3 | 29.9 | 28.8 | .17 / .30 / .42 / .60 |
| rep2 frozen copy | 1466.7 | 29.4 | 28.1 | .25 / .30 / .53 / .60 |

- The four ratings span 1431-1487 (std 23); every pairwise difference is within 1.31 combined se_boot (largest
  55 Elo, rep1 frozen vs rep2 checkpoint; z of the six pairs 0.12-1.31). Before (random pairs per rating) the same
  parameters gave 1491 +- 41 and 1378 +- 31 (113 apart). Pooling all 640 games: 1464, se 14.7, se_boot 17.0 (the
  bootstrap merges the four plays of a board into one cluster).
- se_boot / se is 0.94-1.04 here: with each board played in both seats the board effect largely cancels inside the
  cluster (on the same board and seat two repeats agree on 53-67 % of outcomes), so the analytic SE is roughly right
  for scheduled ratings. On the old random-pair games the bootstrap is 7-21 % larger than the analytic SE (above).
- **Trainer hook end to end** (`pilot_ppo.py --recipe=mock --bo1=False --total_updates=20 --eval_every=10
  --arena_every=1 --arena_games=20`, local server, trainer under memguard at 8 GB, peak 3.4 GB): the eval at update 10
  launched the rating; the eval at 20 was skipped (still running); the result landed at update 20 in
  `train_log.jsonl` and `diagnostics/diag_10.json`: anchored Elo 1055, `eval/anchored_elo_se` 97.6 (= se_boot),
  `_analytic` 96.0, `eval/anchored_pairs` 10, `eval/anchored_pairing` md_v1-n64-s0-1d8e3b98, 20 games (pikapro-mbp
  .10, pokeenv-random .50, pairs 0-4 each), 0 problems, 39 s.

## Play the policy yourself (`python -m arena play`)

A checkpoint becomes a bot account on the local server that accepts challenges from people in the Showdown browser
UI: Reg M-D Bo1 (`gen9championsvgc2026regmd`), team preview, bring 6 pick 4.

```sh
python -m arena play --ckpt runs/pilot/ppo                        # latest params_*.msgpack of a run (or its elo/)
python -m arena play --ckpt runs/pilot/ppo/params_5000.msgpack    # one snapshot; ckpt.msgpack works too
python -m arena play --ckpt random:64x2:s0                        # a randomly initialised policy (smoke test)
python -m arena play --ckpt ... --team 00018963bb88               # a corpus sheet by sheet_sha256 prefix
python -m arena play --ckpt ... --team my_team.txt                # a Showdown export / packed team, or a .jsonl pool
python -m arena play --ckpt ... --name MyBot --max-battles 4 --port 8791 --greedy
```

What it does (`play.py`, bot in `runners/play_runner.py`):

- **Teams.** By default it draws `--pool-size` (32) sheets from `data/teams/real_sheets_md_v1.jsonl` (`--seed`),
  validates them with the server's own TeamValidator for the format (`tools/team_tool.js`; illegal ones are listed
  and dropped) and gives each battle a random one of them. `--team` takes one sheet or your own team/pool instead.
- **Server.** Starts the arena server (`server.py`) or reuses the one on `--port`, whatever its bind.
- **Bot.** Runs in `arena-venvs/policy` (Setup above), on macOS under `scripts/memguard.sh` (`ARENA_MEM_CAP_GB`,
  default 10; `ARENA_MEMGUARD=0` turns it off). It compiles before it logs in (~30-60 s, peak RSS ~5.3 GB with a Bo1
  belief checkpoint, ~3.7 GB idle). It accepts challenges from anyone, at most `--max-battles` (4) at once. Further
  challenges stay open until a battle ends. Decisions go through the same path as `rate`: policy_runner's
  PolicyHandler, tracker, observe, policy, legality check, random-legal fallback. Each battle's state lives on its
  room, so concurrent battles stay separate. Challenges in another format (Bo3, M-C, ...) or with custom rules are
  rejected. The battle timer is turned on (`--no-timer` to skip), so abandoned battles end. Actions are sampled
  like the trainer's evaluation; `--greedy` picks the argmax.
- **Console.** It prints the URL, each challenge and verdict, and each result with the running score against that
  opponent and the team the bot used (one line per Pokémon, to show your opponent). Ctrl-C stops the bot and
  forfeits unfinished battles. The server keeps running (`python -m arena.server stop`).
- **Tally.** One JSONL row per battle in `--tally` (default `<workspace>/arena-play/tally.jsonl`, outside git):
  `ts, room, player (ckpt:<run>/<u>), bot, opponent, side, won, tie, finished, turns, reason, team_id, decisions,
  fallbacks, mask_mismatch, invalid, think_ms`. Battle logs go to `--log-dir` (`<workspace>/arena-play/logs`). Both
  hold your friends' user names: they stay on this machine and are never committed.

**How humans play.** Open the printed URL (`http://localhost:8791/` on this Mac). The PS server has no web client
of its own: its index page sends the browser to Showdown's hosted web client for this server
(`https://localhost--8791.psim.us/`, or `http://<ip>--<port>.insecure.psim.us/` for another host). That client
runs in the browser and connects back to *your* server over a websocket, so the battles stay on your machine. The
browser does load the client from Showdown's site, and choosing a name asks Showdown's login server (as on any
custom server). Nothing in arena connects there, and pikapro refuses those hosts. Then:

1. Pick a name: any unused name works on this `--no-security` server, registered or not.
2. Teambuilder, new team, format `[Gen 9 Champions] VGC 2026 Reg M-D`: build or import 6 Pokémon. The server
   validates the team when you challenge.
3. Find the user (`--name`, default `VGCJaxBot`), Challenge, pick that format and your team, then play.

To run without Showdown's hosted client at all, build pokemon-showdown-client yourself and serve it locally
(`testclient.html?~~localhost:8791`). That is outside this repo, and it is your call whether to download it.

**Limits.** On a `--no-security` server every account is unregistered, and Showdown lets unregistered users neither
PM nor chat in battle rooms. So the bot cannot post its team or say why it rejected a challenge: both go to the
operator's console. Bo1 only (the policy's Bo1 belief); no Open Team Sheets. Battles run one decision at a time in
one process (~15 ms per decision with a small model plus the belief step), fine for a few humans at once.

### Sharing with friends (not on this Mac)

The server binds `127.0.0.1` by default: nothing off this machine can reach it. Exposing it is your decision, and
the server is deliberately insecure (`--no-security`: anyone who reaches it can take any free name, no throttling,
no IP checks). Share it only with people you trust, and stop it when you are done.

- **Same LAN / Wi-Fi.** `python -m arena.server stop` (if it runs with the default bind), then
  `python -m arena play --ckpt ... --bind 0.0.0.0`. It prints `http://<your LAN IP>:8791/` for friends. macOS may
  ask whether to accept incoming connections for `node`. `--bind <one interface's IP>` limits it to that interface.
  The bind is recorded (`ps-server/logs/arena-<port>.bind`); rating jobs reuse the running server, so stop it (or use
  another `--port` for play) to go back to localhost-only.
- **Over the internet: a tunnel you run yourself** (arena never opens one). Keep the default bind and point the
  tunnel at `http://localhost:8791`:
  - `cloudflared tunnel --url http://localhost:8791` prints an `https://<random>.trycloudflare.com` URL. Friends
    open it and the index page sends them to `https://<random>-trycloudflare-com.psim.us/`, whose client connects
    to the tunnel over `wss`.
  - Tailscale: friends on your tailnet use `--bind 0.0.0.0` (or your tailnet IP) and `http://<tailnet IP>:8791/`,
    or `tailscale serve`/`funnel` to port 8791.

  Not tested here (no tunnel was opened). The websocket must pass through, which both tools do by default.

From a git worktree, set `ARENA_PS_TREE` and `ARENA_VENVS` to the workspace's `ps-server` and `arena-venvs`: the
defaults are relative to the checkout's parent.

**Tests** (`tests/unit/test_arena_play.py`): challenge verdicts, the format id, checkpoint path resolution, team
selection, the console team lines, the bind config block, URLs and the tally run by default (plus the team
validation through node when the server tree exists). `ARENA_PLAY_E2E=1` adds one end-to-end battle on port 8793:
the policy bot (random init) against pikapro's random bot as the challenger; it checks the tally row (finished,
opposite result, team id, decisions, 0 fallbacks / mask mismatches).

## What remains

- **Paired anchor recalibration** (`calibrate --paired`, then `ladder init --force --ratings`): optional; the
  anchors' ratings still come from random-pair games (see "Team-pair schedule").
- **pokeenv-mbp and the Commander team**: with md_v1 team `ee97e6c4c7a0` (Tatsugiri-Mega + Dondozo, Commander)
  poke-env's max-base-power player sends runs of rejected choices ("You sent more choices than unfainted Pokemon";
  probably a choice for the commanding Tatsugiri, not confirmed): 1 of the 640 paired-record games (370 invalid) and 3 of the 1920 paired calibration games (20,
  35, 622 invalid; schedule pairs 14, 22, 44). The games still finish and count. The old random-pair calibration never
  drew it for pokeenv-mbp. Fix in the pokeenv runner (drop the commanding slot's choice) or exclude the team.
- **Running on a training box** (GPU or CPU): Node >= 22; the `ps-server` copy (built `oracle/ps` rsynced, or
  `python -m arena.server start` copies it from a built `oracle/ps`); the three venvs (pikapro, pokeenv, policy; Setup
  above; `ARENA_VENVS`); `python -m arena.server start` once; the ladder file and, if it has rungs, the store
  directories (`ARENA_LADDER_STORE`). `scripts/memguard.sh` is macOS-only: on Linux the policy runner runs unguarded
  unless `ARENA_MEMGUARD=1` (it peaks at about 5 GB with a Bo1 belief checkpoint). Each rating uses a CPU core per
  side plus the server, about 0.5-1 s per game plus about 35 s per block to compile a Bo1 client (a 160-game rating
  against 4 references: about 12 min), never the GPU.

### Ladder revision 2 (2026-12-09)
Superseded by r3 (see "VGC-Bench BC anchor"), whose anchor block is the joint refit of these games plus vgcbench-bc's.
The anchors were re-calibrated on the fixed pairing schedule and adopted as `r2-5350b4fe`: 7,680 games
(4 seeded rounds × 64 pairs × both seats × 15 anchor pairs, `arena/ladder_v2/results_calibrate_paired.jsonl`, fit in
`arena/ladder_v2/anchor_ratings_paired.json`), played after the poke-env runner fix for a commanding Tatsugiri
(0 invalid choices; 2 `[Unavailable choice]`s). Run the consistency check against these games:
`python -m arena ladder --check --results arena/ladder_v2/results_calibrate_paired.jsonl` (the default results file
holds the old random-pair calibration, which the r2 ratings are not fitted to).

## VGC-Bench BC anchor (`vgcbench-bc`)

The behaviour-cloning policy of VGC-Bench (github.com/cameronangliss/vgc-bench, MIT; Angliss et al., arXiv
2506.10326), trained on open-team-sheet Reg M-A / M-B Showdown replays, played as an anchor on the local server.
Identity `vgcbench-bc@d79f953-bc100-57f5edca` (source commit + checkpoint + sha256 prefix: a new commit or checkpoint
is a new player).

**Setup** (outside the project env; torch / SB3 exist only in this venv, the engine and trainer never import them):

```sh
MEM_CAP_GB=6 bash scripts/memguard.sh bash arena/setup_vgcbench.sh
```

clones vgc-bench at `d79f9532947ac114dce1dda2456a590afcd375b2` (2026-07-25, last commit) into
`<workspace>/third_party/vgc-bench`, downloads `results/saves_bc/seed1/100.zip` of HF `cameronangliss/vgc-bench-models`
(MIT) at revision `204c76741829ca0681629e41382043c385850d5c` into `<workspace>/third_party/vgcbench-models/` (sha256
`57f5edcab415cf6ccc1b6231923c8b66d3b1b7249b6b2562b97531471e4ca60b`, checked by the script and by the runner before every
load), and installs `arena-venvs/vgcbench` (Python 3.12) from `requirements-vgcbench.txt`: torch 2.12.0 (CPU),
stable-baselines3 2.8.0, gymnasium 1.2.3, numpy 2.5.5, poke-env fork `cameronangliss/poke-env@379a04628e42` (branch
vgc-bench); 622 MB. vgc-bench itself is not pip-installed (its pyproject pulls imitation, open-spiel, transformers,
accelerate, tensorboard, none needed to play): the runner imports `vgc_bench.src.*` from the clone. The checkpoint was
saved with the same torch / SB3 versions (Python 3.12.3). `VGCBENCH_THIRD_PARTY`, `VGCBENCH_DIR`, `VGCBENCH_MODEL`
override the paths.

**Runner** (`runners/vgcbench_runner.py`, the common runner contract): VGC-Bench's own `PolicyPlayer` (observation
embedding with `fake_rating=2000` as in play.py, the fork's action mask and action -> order, policy-chosen team
preview), with these adaptations, all in the runner:

- policy `sample` (the anchor): samples from the masked distribution, as VGC-Bench's `play.py` does (PolicyPlayer's
  default `deterministic=False`); seeded per process. `argmax` exists for comparison only.
- loading: the policy class is built with the checkpoint's kwargs (d_model 256, choose_on_teampreview) and `policy.pth`
  loaded with `torch.load(weights_only=True)`, strict. SB3's `PPO.load` (which unpickles the zip's cloudpickled
  entries) is never called. 2,941,335 parameters, 11.2 MB fp32 (zip 11.9 MB).
- vocabulary: VGC-Bench indexes abilities / items / moves with `list.index` over `data/*.json` (scraped 2026-06, Reg M-B
  era; 322 / 586 / 955 entries) and raises on an unknown id. The lists are replaced by lists whose `index` maps an
  unknown id to the entry VGC-Bench itself uses for an unrevealed / missing value (`null` for abilities,
  `unknown_item` for items, `no move` for moves) and counts it (row key `vocab_unknown`). **Audit** against the M-D
  legal pool of the pinned PS (`tools/datagen/legal_pool.js --format gen9championsvgc2026regmd --mod champions`: 228
  abilities, 178 items, 520 moves, 319 + 97 species / formes): missing are only the abilities **Aura Guard** (Mega
  Lucario-Z) and **Special Order** (the three Mega Tatsugiri formes), both mapped to `null`; every legal item and move
  is in the vocabulary, and the fork's gen9 pokedex / movedex hold every legal species and forme (base stats and types
  equal PS's champions mod; its own ability list for Lucario-Mega-Z says Adaptability, the request / protocol say Aura
  Guard). Moves are embedded from the fork's plain gen9 move data, not Champions' changed moves (as in training).
- Champions stat points: the policy reads own stats from the request (SPs included) and opponents' as -1, so SPs need
  nothing; Mega Evolution is in the fork's action space (`can_mega_evolve` from the request) and the model Mega Evolves.
- Commander: orders pass through the poke-env runner's `_drop_commanding` (the fork's mask leaves a commanding slot
  only `pass`, which PS rejects in slot a).
- open team sheets: play.py accepts them, but in a Bo1 the fork then waits for a `|showteam|` that never comes when
  the opponent declines (every other anchor does; sheets need both players), so the runner declines. The model was
  trained on OTS replays, so it plays here with less opponent information than in training.
- fallbacks: an exception in the policy code sends a random legal order (`fallbacks`), as in the poke-env runner.

**Smoke** (`ladder_v3/results_smoke_vgcbench.jsonl`: `calibrate --paired --anchors vgcbench-bc pikapro-sh pokeenv-sh
--include vgcbench-bc --games-per-pair 10 --seed 0`, schedule pairs 0-9, both seats): 40 / 40 games ok, 0 invalid,
0 `[Unavailable choice]`, 0 fallbacks, 0 vocabulary misses, both sides; score 0.30 vs pikapro-sh, 0.25 vs pokeenv-sh
(about 1390 +- 73 against the r2 ladder, for orientation only). A further 12 games on the Commander-team pairs 14, 22,
44 (not committed): 0 invalid / unavailable / fallbacks; 2 vocabulary misses (an opponent's Special Order, mapped);
the model never led Tatsugiri + Dondozo itself in those games, so its own Commander path is not yet exercised live.

**Speed** (Mac CPU, one torch thread, batch 1): load 1.1-2.3 s (5.8 s cold); a decision (embedding + mask + forward +
order) 2.4-2.6 ms median, 3.4-4.7 ms p90, first decision of a process 3.4-37 ms; the bare forward pass 0.9 ms. Games
take ~0.1-0.2 s inside a block plus ~2-3 s per block (process start, torch import); the 40-game smoke took 12.8 s end
to end. Peak RSS of the whole match (both runners) 0.56 GB.

**Ladder revision 3 (2026-12-09).** The ladder's anchor ratings are now recomputable: one joint
Bradley-Terry fit over all committed anchor-vs-anchor games on the schedule, only the origin pinned
(`arena/anchor_fit.py`; the r2 block is reproduced exactly by that procedure on `ladder_v2/results_calibrate_paired.jsonl`,
`python -m arena ladder anchors --results arena/ladder_v2/results_calibrate_paired.jsonl`). r3 was built with:

```sh
for s in 0 1 2 3; do   # the r2 calibration's 4 rounds: 64 pairs x both seats per anchor pair and round
  python -m arena.calibrate --paired --include vgcbench-bc --games-per-pair 64 --seed $s \
      --results arena/ladder_v3/results_vgcbench.jsonl --out /tmp/fit_round$s.json --work /tmp/r3_round$s
done
python -m arena ladder anchors --write --results arena/ladder_v2/results_calibrate_paired.jsonl \
    arena/ladder_v3/results_vgcbench.jsonl          # joint refit, every anchor's shift printed, rev 3
python -m arena ladder anchors --check              # rebuild from the files ladder.json lists: exact match
python -m arena ladder --check --results arena/ladder_v2/results_calibrate_paired.jsonl arena/ladder_v3/results_vgcbench.jsonl
```

3,072 games (6 anchors x 4 rounds x 64 pairs x 2 seats, runner seeds 0-3; the r2 calibration's seeds were not
recorded, 0-3 assumed), one worker, 4 min 39 s (about 0.09 s per game; peak RSS 0.58 GB). All 3,072 ok; 0 invalid,
0 `[Unavailable choice]`, 0 fallbacks, 0 unknown lines on both sides; 222 vocabulary misses, all `specialorder` (an
opponent's or its own Mega Tatsugiri, mapped to `null`); in 4 games the model commanded with its own Tatsugiri
(0 invalid). Scores of vgcbench-bc: pikapro-random .936, pokeenv-random .922, pokeenv-mbp .562, pikapro-mbp .484,
pokeenv-sh .365, pikapro-sh .242 (512 games each).

Joint refit of the 10,752 games (`r3-f2bf9d3d`; `anchor_fit` in ladder.json lists both files with their sha256):

| anchor | r2 | r3 | shift | se | se_boot |
|---|---|---|---|---|---|
| pikapro-sh@0.3.0 | 1594.7 | 1603.9 | +9.2 | 13.7 | 13.5 |
| pokeenv-sh@0.17.0 | 1523.7 | 1527.2 | +3.5 | 13.2 | 13.7 |
| pikapro-mbp@0.3.0 | 1404.8 | 1414.6 | +9.8 | 12.7 | 12.4 |
| **vgcbench-bc@d79f953-bc100-57f5edca** | - | **1412.5** | new | 12.7 | 12.5 |
| pokeenv-mbp@0.17.0 | 1338.7 | 1350.5 | +11.8 | 12.4 | 11.3 |
| pikapro-random@0.3.0 | 1000.0 | 1000.0 | origin | 0 | 0 |
| pokeenv-random@0.17.0 | 980.9 | 985.3 | +4.4 | 12.0 | 12.3 |

Every shift is below one SE. `ladder anchors --check` reproduces the block exactly; `ladder --check` on both files:
every drift 0.0 (the fixed ratings are the free fit). vgcbench-bc lands level with pikapro-mbp, below both
simple-heuristics anchors. Here it plays without open team sheets, on M-D teams
and with Champions-era abilities partly unknown to it, so it is a mid-ladder anchor, not a top one. The runner needs
no GPU. `rate` and `promote` skip references whose venv is missing (`Ladder.playable`), so a machine without
`arena-venvs/vgcbench` can still rate and promote checkpoints on r3.
