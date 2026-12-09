"""Rate a policy checkpoint against the reference ladder (every ladder rating held fixed), choosing opponents adaptively.

    python -m arena rate run:runs/pilot/ppo@5000 [--games 100] [--se-target 40] [--ladder arena/ladder.json]
    python -m arena rate random:64x2:s0 --games 20               # a randomly initialised policy (smoke test)
    python -m arena rate run:runs/pilot/ppo@5000 --fit-only      # refit from the results file, no games
    python -m arena rate run:... --anchors pikapro-sh pikapro-mbp --games 20   # fixed opponents, --games EACH

Adaptive (default): rounds of ``--batch`` games (half per seat, fixed pool team pairs) against one reference at a time,
picked by arena.ladder.select_opponent from the current estimate: references whose expected score lies in ``--band``
(default 0.1-0.9), most information per game first (p(1-p), discounted by games already played against it). The
first round starts at ``--estimate`` (the trainer passes the previous anchored rating) or the ladder's median. After
each round the checkpoint is refit with the whole ladder fixed (elo.fit_with_fixed) over all its games in ``--out``
(this session's only with --session-only); play stops when the SE reaches ``--se-target``, the session has played
``--games`` games, or no reference is informative and the nearest has had two rounds already. Rows record the
ladder version (row key ``ladder``). The report gives rating +- SE, games and score per opponent, the client's problem
counts, a warning when the rating is above the top rung ("rating extrapolated; promote a new reference"), and whether
it qualifies as a new rung (``python -m arena promote <spec>``; arena/ladder.py promotion_check).

`rate()` is the programmatic entry; train/arena_hook.py runs this CLI in the background with ``--json-out``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

from arena import anchors, elo, ladder as L, results, server

DEFAULT_BAND = (0.1, 0.9)


def rate(spec: str, ladder: str | None = None, games: int = 100, batch: int = 10, se_target: float = 40.0,
         band=DEFAULT_BAND, estimate: float | None = None, opponents=None, pool: str | None = None,
         port: int = server.DEFAULT_PORT, seed: int = 0, out: str = anchors.RESULTS, work: str | None = None,
         session_only: bool = False, verbose: bool = True, store: str | None = None, play=None,
         n_boot: int = L.N_BOOT, boot_seed: int = L.BOOT_SEED) -> dict:
    """``opponents`` (ladder player ids or anchor names) switches to fixed mode: ``games`` games against each.
    ``play`` replaces anchors.play_match (tests)."""
    t0 = time.time()
    lad = L.Ladder.load(ladder, store)
    ver, ratings = lad.version, lad.ratings()
    pool = pool or lad.doc.get("pool", "md_v1")
    # references this machine can play: an anchor whose venv is missing (e.g. vgcbench-bc without
    # arena/setup_vgcbench.sh) is skipped by the adaptive choice, so the trainer hook keeps working without it
    choosable = ratings if play is not None else {p: r for p, r in ratings.items() if lad.playable(p)}
    if verbose and len(choosable) < len(ratings):
        print(f"[rate] skipping references without a venv: {sorted(set(ratings) - set(choosable))}", flush=True)
    play = play or anchors.play_match
    player = anchors.meta(spec)["player"]
    batch = max(2, batch + batch % 2)          # even: both seats equally
    prior_rows = [] if session_only else results.load(out)
    session: list[dict] = []
    stop = None
    log = []

    def run(ref, n):
        rows = L.play_ref(lad, play, ref, spec, player, n, prior_rows + session, pool=pool, port=port,
                          seed=seed + len(log), out=out, work=work, verbose=verbose)
        session.extend(rows)
        log.append(dict(opponent=ref, games=n + n % 2, pairs=sorted({r.get("pair") for r in rows} - {None})))

    if opponents:
        by_name = {v.get("anchor"): p for p, v in lad.players.items() if v.get("anchor")}
        for o in opponents:
            ref = o if o in ratings else by_name.get(o)
            if ref is None:
                raise ValueError(f"{o!r} is not on the ladder {lad.path}")
            run(ref, games)
        stop = "fixed opponents"
    else:
        while True:
            g = L.player_games(player, prior_rows + session, ratings)
            fit = L.fit_rating(player, prior_rows + session, ratings, n_boot, boot_seed) if g else None
            est = fit["elo"] if fit else (estimate if estimate is not None else sorted(ratings.values())[len(ratings) // 2])
            played = sum(x["games"] for x in log)
            if fit and fit["se_used"] <= se_target:
                stop = f"SE {fit['se_used']:.0f} <= {se_target:.0f} (bootstrap {fit['se_boot']:.0f}, analytic {fit['se']:.0f})"
                break
            if played >= games:
                stop = f"game budget {games}"
                break
            counts = {p: v["games"] for p, v in L.per_opponent(player, g).items()}
            ref, inb = L.select_opponent(est, choosable, counts, band, batch)
            if not inb and counts.get(ref, 0) >= 2 * batch:
                stop = f"no reference in the band {list(band)}; {ref} already has {counts[ref]} games"
                break
            if verbose:
                print(f"[rate {player}] estimate {est:.0f}" + (f" +- {fit['se_used']:.0f}" if fit else "")
                      + f" -> {min(batch, games - played)} games vs {ref} ({ratings[ref]:.0f}, expected "
                      f"{elo.expected_score(est, ratings[ref]):.2f}{'' if inb else ', outside the band'})", flush=True)
            n = min(batch, games - played)
            run(ref, n)
    res = fit_player(player, prior_rows + session if not session_only else session, session, lad, n_boot=n_boot,
                     boot_seed=boot_seed)
    res.update(stop=stop, rounds=log, session_games=sum(x["games"] for x in log), seconds=time.time() - t0, spec=spec)
    return res


def fit_player(player: str, rows: list[dict], session_rows: list[dict] | None = None, lad=None,
               ladder: str | None = None, n_boot: int = L.N_BOOT, boot_seed: int = L.BOOT_SEED) -> dict:
    lad = lad or L.Ladder.load(ladder)
    ratings = lad.ratings()
    games = L.player_games(player, rows, ratings)
    if not games:
        raise ValueError(f"no ok game of {player} against a ladder reference")
    t0 = time.time()
    fit = L.fit_rating(player, rows, ratings, n_boot, boot_seed)
    boot_seconds = time.time() - t0
    per = L.per_opponent(player, games)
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
    top_p, top_r = lad.top()
    extrap = L.above_top(fit["elo"], per, lad)
    promo = L.promotion_check(player, fit["elo"], fit["se_used"], per, lad)
    sch = lad.schedule
    return dict(player=player, elo=fit["elo"], se=fit["se"], se_boot=fit["se_boot"], se_used=fit["se_used"],
                clusters=fit["clusters"], n_boot=fit["n_boot"], boot_seconds=boot_seconds, games=len(games), vs=per,
                problems=probs, refs={p: ratings[p] for p in per}, ladder=lad.version,
                ladder_path=anchors.record_path(lad.path) if lad.path else None,
                pairing=sch.id if sch else None, top=top_p, top_elo=top_r, extrapolated=extrap, promotion=promo)


def report(res: dict) -> str:
    lines = [f"{res['player']}: Elo {res['elo']:.0f} +- {res['se_used']:.0f} over {res['games']} games, "
             f"{res['clusters']} team pairs (SE bootstrap {res['se_boot']:.0f}, analytic {res['se']:.0f}; ladder "
             f"{res['ladder']}, pairings {res.get('pairing')})" + (f"; stop: {res['stop']}" if res.get("stop") else "")]
    for k, v in sorted(res["vs"].items(), key=lambda kv: -res["refs"][kv[0]]):
        lines.append(f"  vs {k:<40} ({res['refs'][k]:>6.0f})  score {v['score']:.2f} over {v['games']} games")
    if res["extrapolated"]:
        lines.append(f"WARNING: rating extrapolated above the top rung {res['top']} ({res['top_elo']:.0f}); promote a "
                     "new reference (python -m arena promote <an earlier checkpoint in the band>)")
    p = res["promotion"]
    if p["offer"]:
        lines.append(f"eligible as a new rung: python -m arena promote {res.get('spec', '<spec>')}"
                     f" (score {p['score_vs_nearest']:.2f} vs {p['nearest']})")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arena rate")
    ap.add_argument("spec", help="run:<run_dir>[@<update>] or random:<d_model>x<depth>[:s<seed>][:open]")
    ap.add_argument("--ladder", default=None, help="ladder file (default arena/ladder.json or env ARENA_LADDER)")
    ap.add_argument("--store", default=None, help="ladder store (default env ARENA_LADDER_STORE)")
    ap.add_argument("--games", type=int, default=100,
                    help="adaptive: game budget of this session; with --anchors: games per opponent")
    ap.add_argument("--batch", type=int, default=10, help="games per adaptive round (even: both seats)")
    ap.add_argument("--se-target", type=float, default=40.0)
    ap.add_argument("--band", type=float, nargs=2, default=list(DEFAULT_BAND),
                    help="informative expected-score band for opponent choice")
    ap.add_argument("--estimate", type=float, default=None, help="initial rating estimate (default: ladder median)")
    ap.add_argument("--anchors", "--opponents", dest="opponents", nargs="+", default=None,
                    help="fixed opponents (anchor names or ladder ids) instead of adaptive choice")
    ap.add_argument("--pool", default=None, help="team pool (default: the ladder's)")
    ap.add_argument("--port", type=int, default=server.DEFAULT_PORT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=anchors.RESULTS)
    ap.add_argument("--work", default=None)
    ap.add_argument("--session-only", action="store_true", help="fit only this run's games")
    ap.add_argument("--fit-only", action="store_true", help="no games: refit the spec's player from --out")
    ap.add_argument("--json-out", default=None, help="also write the result JSON here")
    ap.add_argument("--n-boot", type=int, default=L.N_BOOT, help="team-pair bootstrap resamples")
    ap.add_argument("--boot-seed", type=int, default=L.BOOT_SEED)
    a = ap.parse_args(argv)
    if a.fit_only:
        res = fit_player(anchors.meta(a.spec)["player"], results.load(a.out), ladder=a.ladder, n_boot=a.n_boot,
                         boot_seed=a.boot_seed)
        res["spec"] = a.spec
    else:
        res = rate(a.spec, a.ladder, a.games, a.batch, a.se_target, tuple(a.band), a.estimate, a.opponents, a.pool,
                   a.port, a.seed, a.out, a.work, a.session_only, store=a.store, n_boot=a.n_boot,
                   boot_seed=a.boot_seed)
    print(report(res))
    s = json.dumps(res, indent=1, default=lambda x: None if isinstance(x, float) and not math.isfinite(x) else str(x))
    print(s)
    if a.json_out:
        with open(a.json_out + ".tmp", "w") as f:
            f.write(s + "\n")
        os.replace(a.json_out + ".tmp", a.json_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
