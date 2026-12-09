"""Anchor calibration: round robin between anchors on the local server, then a Bradley-Terry fit with one fixed.

    python -m arena.server start
    python -m arena.calibrate --games-per-pair 50                  # every anchor pair, 50 games per ordered pair
    python -m arena.calibrate --anchors pikapro-random pikapro-sh pokeenv-random --games-per-pair 20
    python -m arena.calibrate --fit-only                           # refit arena/results.jsonl
    python -m arena.calibrate --paired --games-per-pair 64 --results arena/results_paired.jsonl \
        --out arena/anchor_ratings_paired.json                     # on the ladder's pairing schedule (optional)

The fit uses every ok anchor-vs-anchor game in the results file (all calibration rounds accumulate) with
``--fixed`` (default pikapro-random at its pinned version) held at ``--fixed-elo`` (1000), and writes
arena/anchor_ratings.json: per anchor its rating, SE, games, score and library version. ``load_anchor_ratings()``
returns {player: elo} for ``elo.fit_with_fixed`` (rating our checkpoints with the anchors held fixed).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

from arena import anchors, elo, pairings, results, server

ARENA = os.path.dirname(os.path.abspath(__file__))
RATINGS = os.path.join(ARENA, "anchor_ratings.json")
DEFAULT_FIXED = "pikapro-random"


def run_round_robin(names, games_per_pair, pool, port, seed, out, schedule=None, play=None, include=None, work=None):
    """Every anchor pair, ``games_per_pair`` games per ordered pair (seat). With ``schedule`` (arena/pairings.py
    Schedule, ``--paired``) each anchor pair plays the schedule's next ``games_per_pair`` unplayed team pairs (both
    seats each), as checkpoints are rated; else seeded random pairs per match."""
    play = play or anchors.play_match
    for a, b in itertools.combinations(names, 2):
        if include and a not in include and b not in include:
            continue       # --include: only the pairs with a new anchor (adding one to an existing calibration)
        if schedule is None:
            # play_match splits its games over both seats: 2 * games_per_pair gives games_per_pair per ordered pair
            play(a, b, 2 * games_per_pair, pool=pool, port=port, seed=seed, out=out, **({"work": work} if work else {}))
            continue
        pa, pb = anchors.meta(a)["player"], anchors.meta(b)["player"]
        idx = schedule.next_pairs(pairings.played_counts(pa, pb, results.load(out), schedule.id), games_per_pair)
        play(a, b, 2 * games_per_pair, pool=schedule.pool, port=port, seed=seed, out=out,
             extra=dict(pairing=schedule.id), pairs=schedule.rows(idx), **({"work": work} if work else {}))


def fit_anchors(rows, fixed_player: str, fixed_elo: float) -> dict:
    players = {anchors.meta(n)["player"]: n for n in anchors.ANCHORS}
    games = results.bt_games(rows, set(players))
    fit = elo.fit(games, {fixed_player: fixed_elo})
    score = {}
    for a, b, s in games:
        score[a] = score.get(a, 0.0) + s
        score[b] = score.get(b, 0.0) + 1.0 - s
    out = {}
    for p in sorted(fit["ratings"], key=lambda q: -fit["ratings"][q]):
        if p not in players:
            continue
        m = anchors.meta(players[p])
        out[p] = dict(elo=round(fit["ratings"][p], 1), se=round(fit["se"][p], 1), games=fit["games"][p],
                      score=round(score.get(p, 0.0) / fit["games"][p], 3) if fit["games"][p] else None,
                      anchor=m["anchor"], version=m["version"])
    pools = sorted({r.get("pool") for r in rows if r.get("ok")} - {None})
    return dict(fixed={fixed_player: fixed_elo}, ratings=out, n_games=len(games), format=server.FORMAT,
                ps=anchors.PS_COMMIT, pools=pools, ts=results.now(), method="Bradley-Terry MLE, prior sigma 1000 Elo, "
                "SE from the inverse penalised Hessian over free players")


def load_anchor_ratings(path: str = RATINGS) -> dict:
    """{player: elo} of the calibrated anchors (fixed player included)."""
    d = json.load(open(path))
    return {p: v["elo"] for p, v in d["ratings"].items()}


def table(rows, names) -> str:
    """Score of row player vs column player (both seats pooled) over ok games."""
    players = [anchors.meta(n)["player"] for n in names]
    s, n = {}, {}
    for a, b, x in results.bt_games(rows, set(players)):
        s[(a, b)] = s.get((a, b), 0) + x
        s[(b, a)] = s.get((b, a), 0) + 1 - x
        n[(a, b)] = n.get((a, b), 0) + 1
        n[(b, a)] = n.get((b, a), 0) + 1
    w = max(len(x) for x in names) + 2
    lines = [" " * w + "".join(f"{x[:12]:>14}" for x in names)]
    for i, a in enumerate(players):
        cells = []
        for j, b in enumerate(players):
            cells.append(f"{'-':>14}" if i == j or (a, b) not in n else f"{s[(a, b)] / n[(a, b)]:>8.2f} ({n[(a, b)]:>3})")
        lines.append(f"{names[i]:<{w}}" + "".join(cells))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m arena.calibrate")
    ap.add_argument("--anchors", nargs="+", default=list(anchors.ANCHORS), choices=sorted(anchors.ANCHORS))
    ap.add_argument("--games-per-pair", type=int, default=50, help="games per ordered pair (seat)")
    ap.add_argument("--pool", default="md_v1")
    ap.add_argument("--port", type=int, default=server.DEFAULT_PORT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default=anchors.RESULTS)
    ap.add_argument("--out", default=RATINGS)
    ap.add_argument("--fixed", default=DEFAULT_FIXED, choices=sorted(anchors.ANCHORS))
    ap.add_argument("--fixed-elo", type=float, default=1000.0)
    ap.add_argument("--fit-only", action="store_true")
    ap.add_argument("--paired", action="store_true",
                    help="play the ladder's pairing schedule (the same team pairs checkpoints are rated on) and fit "
                    "only scheduled games; use a fresh --results and --out, then python -m arena ladder init --force "
                    "--ratings <out> (a new ladder revision)")
    ap.add_argument("--ladder", default=None, help="--paired: the ladder whose schedule to play")
    ap.add_argument("--work", default=None, help="directory for team files, runner stderr and battle logs")
    ap.add_argument("--include", nargs="+", default=None, choices=sorted(anchors.ANCHORS),
                    help="play only the anchor pairs that include one of these (a new anchor against the others)")
    a = ap.parse_args(argv)
    sched = None
    if a.paired:
        from arena import ladder as L
        sched = L.Ladder.load(a.ladder).schedule
        if sched is None:
            ap.error("--paired: the ladder has no pairing schedule (python -m arena ladder pairings)")
        if a.out == RATINGS or a.results == anchors.RESULTS:
            ap.error("--paired: give a fresh --results and --out (the committed calibration stays as it is)")
    if not a.fit_only:
        run_round_robin(a.anchors, a.games_per_pair, a.pool, a.port, a.seed, a.results, schedule=sched,
                        include=a.include, work=a.work)
    rows = results.load(a.results)
    if sched is not None:
        rows = [r for r in rows if r.get("pairing") == sched.id]
    d = fit_anchors(rows, anchors.meta(a.fixed)["player"], a.fixed_elo)
    with open(a.out, "w") as f:
        json.dump(d, f, indent=1)
        f.write("\n")
    print(json.dumps(results.summary(rows)["totals"]))
    print(table(rows, a.anchors))
    for p, v in d["ratings"].items():
        print(f"{p:<26} {v['elo']:>8.1f} +- {v['se']:<6.1f} games {v['games']:<5} score {v['score']}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
