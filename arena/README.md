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

## Setup

The anchors run in their own venvs outside the project env (they are not in `pyproject.toml`). From the workspace
directory that holds `vgc-jax/`:

```sh
uv venv -p 3.12 arena-venvs/pikapro
VIRTUAL_ENV=$PWD/arena-venvs/pikapro uv pip install -r vgc-jax/arena/requirements-pikapro.txt
uv venv -p 3.12 arena-venvs/pokeenv
VIRTUAL_ENV=$PWD/arena-venvs/pokeenv uv pip install -r vgc-jax/arena/requirements-pokeenv.txt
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

## What remains

- **Phase 2: our policy's Showdown client.** A websocket player (its own small process; JAX under memguard) that
  turns each `|request|` JSON plus the room's protocol lines into our `Obs`, runs the policy and sends the choice.
  Pieces that exist: `vgcjax/interop/ps_choice.py` (`to_ps_choice(joint, request, ps_order, phase)`, round-trip
  tested against PS), `oracle/lib/protocol.js` (PS protocol -> PublicEvents, the same kinds as
  `vgcjax/battle/events.py`), `oracle/lib/player.js` `legalOptions` (request -> legal per-slot options, already diffed
  against the engine's masks). Missing: a client-side state tracker that fills the `State` fields `vgcjax/env/obs.py`
  reads from public information only (`from_ps_snapshot` needs PS's omniscient serialised battle, which a client never
  sees), and a request-derived mask in our action layout. Then the player registers as `ckpt:<run>/<update>` in
  `results.jsonl` and is rated with `fit_with_fixed`.
- **Phase 3: VGC-Bench BC checkpoint** as a stronger anchor (its own venv with torch, port of its player).
- **Trainer integration:** an eval hook that plays the current checkpoint against the anchors on the local server and
  logs the anchored Elo next to the self-play Elo (`train/elo.py`).
