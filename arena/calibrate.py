"""Anchor calibration: round robin between anchors on the local server, then a Bradley-Terry fit with one fixed.

    python -m arena.server start
    python -m arena.calibrate --games-per-pair 50                  # every anchor pair, 50 games per ordered pair
    python -m arena.calibrate --anchors pikapro-random pikapro-sh pokeenv-random --games-per-pair 20
    python -m arena.calibrate --fit-only                           # refit arena/results.jsonl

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

from arena import anchors, elo, results, server

ARENA = os.path.dirname(os.path.abspath(__file__))
RATINGS = os.path.join(ARENA, "anchor_ratings.json")
DEFAULT_FIXED = "pikapro-random"


def run_round_robin(names, games_per_pair, pool, port, seed, out):
    for a, b in itertools.combinations(names, 2):
        # play_match splits its games over both seats: 2 * games_per_pair gives games_per_pair per ordered pair
        anchors.play_match(a, b, 2 * games_per_pair, pool=pool, port=port, seed=seed, out=out)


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
    a = ap.parse_args(argv)
    if not a.fit_only:
        run_round_robin(a.anchors, a.games_per_pair, a.pool, a.port, a.seed, a.results)
    rows = results.load(a.results)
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
