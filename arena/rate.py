"""Rate a policy checkpoint against the calibrated anchors (anchor ratings held fixed).

    python -m arena rate run:runs/pilot/ppo@5000 [--anchors pikapro-random pikapro-mbp pikapro-sh] [--games 20]
    python -m arena rate random:64x2:s0 --games 10              # a randomly initialised policy (smoke test)

For each anchor, `games` games on the local server (arena.anchors.play_match: half with the checkpoint as p1, half
as p2, the same team pairs from the fixed pool), rows appended to arena/results.jsonl. Then a Bradley-Terry fit of
the checkpoint with every anchor held at its arena/anchor_ratings.json rating (elo.fit_with_fixed) over its games in
the results file (this session's only with --session-only) prints rating +- SE, the score against each anchor and
the client's problem counts (invalid choices, fallbacks, mask mismatches, unknown protocol lines). Stdlib + numpy
(the checkpoint's own process runs under scripts/memguard.sh).

`rate()` is the programmatic entry (a trainer eval hook calls it with the spec of a saved params_<u>.msgpack).
"""
from __future__ import annotations

import argparse
import json
import sys

from arena import anchors, calibrate, elo, results, server

DEFAULT_ANCHORS = ("pikapro-random", "pokeenv-mbp", "pikapro-mbp", "pikapro-sh")


def rate(spec: str, anchor_names=DEFAULT_ANCHORS, games: int = 20, pool: str = "md_v1",
         port: int = server.DEFAULT_PORT, seed: int = 0, out: str = anchors.RESULTS, work: str | None = None,
         session_only: bool = False, verbose: bool = True) -> dict:
    player = anchors.meta(spec)["player"]
    rows = []
    for name in anchor_names:
        rows += anchors.play_match(spec, name, games, pool=pool, port=port, seed=seed, out=out, work=work,
                                   verbose=verbose)
    return fit_player(player, rows if session_only else results.load(out), rows)


def fit_player(player: str, rows: list[dict], session_rows: list[dict] | None = None) -> dict:
    ratings = calibrate.load_anchor_ratings()
    mine = [r for r in rows if r.get("ok") and player in (r["p1"]["player"], r["p2"]["player"])]
    games = [g for g in results.bt_games(mine) if (g[0] == player and g[1] in ratings)
             or (g[1] == player and g[0] in ratings)]
    if not games:
        raise ValueError(f"no ok game of {player} against a calibrated anchor")
    fit = elo.fit_with_fixed(games, ratings)
    per = {}
    for a, b, s in games:
        opp, sc = (b, s) if a == player else (a, 1.0 - s)
        d = per.setdefault(opp, dict(games=0, score=0.0))
        d["games"] += 1
        d["score"] += sc
    for d in per.values():
        d["score"] = d["score"] / d["games"]
    probs = dict(invalid=0, unavailable=0, fallbacks=0, mask_mismatch=0, unknown_lines=0, decisions=0, not_ok=0)
    for r in (session_rows if session_rows is not None else rows):
        sides = [r.get(s) or {} for s in ("p1", "p2")]
        me = [x for x in sides if x.get("player") == player]
        if not me:
            continue
        probs["not_ok"] += not r.get("ok")
        for k in probs:
            if k != "not_ok":
                probs[k] += int(me[0].get(k) or 0)
    return dict(player=player, elo=fit["ratings"][player], se=fit["se"][player], games=len(games),
                vs=per, problems=probs, anchors={a: ratings[a] for a in per})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arena rate")
    ap.add_argument("spec", help="run:<run_dir>[@<update>] or random:<d_model>x<depth>[:s<seed>][:open]")
    ap.add_argument("--anchors", nargs="+", default=list(DEFAULT_ANCHORS), choices=sorted(anchors.ANCHORS))
    ap.add_argument("--games", type=int, default=20, help="games per anchor (both seats)")
    ap.add_argument("--pool", default="md_v1")
    ap.add_argument("--port", type=int, default=server.DEFAULT_PORT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=anchors.RESULTS)
    ap.add_argument("--work", default=None)
    ap.add_argument("--session-only", action="store_true", help="fit only this run's games")
    ap.add_argument("--fit-only", action="store_true", help="no games: refit the spec's player from --out")
    a = ap.parse_args(argv)
    if a.fit_only:
        res = fit_player(anchors.meta(a.spec)["player"], results.load(a.out))
    else:
        res = rate(a.spec, a.anchors, a.games, a.pool, a.port, a.seed, a.out, a.work, a.session_only)
    print(f"{res['player']}: Elo {res['elo']:.0f} +- {res['se']:.0f} over {res['games']} games  "
          + "  ".join(f"{k} {v['score']:.2f} ({v['games']})" for k, v in res["vs"].items()))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
