"""arena/ladder.py and adaptive arena/rate.py: fast, no server (matches are simulated from known strengths)."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from arena import anchors, elo, ladder as L, pairings, rate as R, results


@pytest.fixture
def lad_path(tmp_path, monkeypatch):
    store = tmp_path / "store"
    monkeypatch.setenv("ARENA_LADDER_STORE", str(store))
    lad = L.Ladder.from_anchor_ratings()
    lad.attach_pairings(os.path.join(pairings.DIR, "md_v1-n64-s0.json"))   # the committed schedule
    lad.doc["rev"] = 0
    p = str(tmp_path / "ladder.json")
    lad.save(p)
    return p


def make_run(tmp_path, name="mockrun", u=150, content=b"params-v1", where="elo"):
    run = tmp_path / name
    (run / where).mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps({"d_model": 64}))
    (run / where / f"params_{u}.msgpack").write_bytes(content)
    return str(run)


class Sim:
    """Stands in for anchors.play_match: outcomes drawn from true Elo strengths by player identity. ``pair_sd``
    plants a team-pair effect: each (unordered players, pair) board shifts A's log-odds by a fixed N(0, pair_sd) draw
    shared by both seat-games (a board that suits one player's style)."""

    def __init__(self, true: dict, seed=0, pair_sd=0.0):
        self.true, self.rng, self.calls = dict(true), np.random.default_rng(seed), []
        self.pair_sd, self.effects = pair_sd, {}

    def strength(self, player):
        for k, v in self.true.items():
            if player == k or player.startswith(k):
                return v
        raise KeyError(player)

    def effect(self, pa, pb, pair):
        if not self.pair_sd or pair is None:
            return 0.0
        key = (min(pa, pb), max(pa, pb), pair)
        if key not in self.effects:
            self.effects[key] = self.rng.normal(0.0, self.pair_sd)
        return self.effects[key] if pa < pb else -self.effects[key]

    def __call__(self, a, b, games, pool="md_v1", port=0, seed=0, out=None, work=None, verbose=False, extra=None,
                 pairs=None):
        pa, pb = anchors.meta(a)["player"], anchors.meta(b)["player"]
        ids = [p[0] for p in pairs] if pairs is not None else None
        self.calls.append((pa, pb, games, dict(extra or {}), ids))
        rows = []
        boards = [(i, s) for s in (0, 1) for i in ids] if ids is not None else [(None, k % 2) for k in range(games)]
        for pair, seat in boards:
            x = (self.strength(pa) - self.strength(pb)) / elo.SCALE + self.effect(pa, pb, pair)
            a_wins = self.rng.random() < 1.0 / (1.0 + np.exp(-x))
            p1, p2 = (pa, pb) if seat == 0 else (pb, pa)
            winner = "p1" if (a_wins == (p1 == pa)) else "p2"
            rows.append(dict(schema=1, ok=True, p1={"player": p1}, p2={"player": p2}, winner=winner, tie=False,
                             pool=pool, pair=pair, **(extra or {})))
        results.append(out, rows)
        return rows


def anchor_truth(lad):
    return {p: v for p, v in lad.ratings().items()}


# ---- ladder file and versioning
def test_ladder_version_stable_and_bumped(lad_path, tmp_path):
    lad = L.Ladder.load(lad_path)
    v0 = lad.version
    assert v0.startswith("r0-") and L.Ladder.load(lad_path).version == v0
    assert set(lad.ratings()) == set(json.load(open(os.path.join(os.path.dirname(L.__file__),
                                                                  "anchor_ratings.json")))["ratings"])
    assert lad.top()[0] == "pikapro-sh@0.3.0"
    v1 = lad.add_rung("ckpt:x-u1-00000000/1", dict(elo=1800.0, se=30.0, games=80, store_dir="x-u1-00000000",
                                                   update=1, params_sha256="0" * 64))
    assert v1.startswith("r1-") and v1 != v0
    lad.save()
    assert L.Ladder.load(lad_path).version == v1
    with pytest.raises(ValueError):
        lad.add_rung("ckpt:x-u1-00000000/1", {})


def test_committed_ladder_is_the_anchor_calibration():
    lad = L.Ladder.load(L.DEFAULT_LADDER)
    from arena import anchor_fit
    # r3+: the anchor block is the joint refit of the committed games the ladder lists (``ladder anchors --check``)
    assert "anchor_fit" in lad.doc
    block, _ = anchor_fit.rebuild(lad)
    assert anchor_fit.compare(lad.players, block) == []
    assert all(v["kind"] == "anchor" for v in lad.players.values())


def test_freeze_store_and_verification(lad_path, tmp_path):
    run = make_run(tmp_path)
    prov = L.freeze(f"run:{run}@150")
    assert prov["player"] == f"ckpt:{prov['store_dir']}/150" and prov["store_dir"].startswith("mockrun-u150-")
    assert prov["params_sha256"] == L.sha256_file(os.path.join(run, "elo", "params_150.msgpack"))
    assert L.freeze(f"run:{run}") == prov                      # latest update, idempotent
    lad = L.Ladder.load(lad_path)
    lad.add_rung(prov["player"], {k: prov[k] for k in ("store_dir", "update", "params_sha256")} | dict(elo=1500.0,
                 se=30.0, games=10))
    assert lad.spec(prov["player"]) == prov["spec"]
    with open(os.path.join(lad.store, prov["store_dir"], "params_150.msgpack"), "wb") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="params_sha256"):
        lad.spec(prov["player"])
    assert lad.spec("pikapro-sh@0.3.0") == "pikapro-sh"


# ---- adaptive opponent selection
def test_select_opponent_band_information_and_spread():
    r = {"a": 1000.0, "b": 1360.0, "c": 1480.0, "d": 1680.0}
    p, inb = L.select_opponent(1420.0, r, {}, (0.1, 0.9), 10)
    assert inb and p in ("b", "c")
    # after 20 games against b, c (in band, nearly as informative) is preferred
    assert L.select_opponent(1400.0, r, {"b": 20}, (0.1, 0.9), 10)[0] == "c"
    # a far-out estimate: no reference in the band -> the nearest, flagged
    assert L.select_opponent(2600.0, r, {}, (0.1, 0.9), 10) == ("d", False)
    assert L.select_opponent(500.0, r, {}, (0.1, 0.9), 10) == ("a", False)


def test_promotion_check_rules(lad_path):
    lad = L.Ladder.load(lad_path)
    per = {"pokeenv-mbp@0.17.0": dict(games=20, score=0.60), "pikapro-mbp@0.3.0": dict(games=20, score=0.35),
           "pikapro-sh@0.3.0": dict(games=20, score=0.20)}
    c = L.promotion_check("ckpt:m/1", 1420.0, 30.0, per, lad)
    assert c["eligible"] and set(c["nearest"]) == {"pokeenv-mbp@0.17.0", "pikapro-mbp@0.3.0"}
    assert c["score_vs_nearest"] == pytest.approx(0.475) and not c["offer"]       # far below the top: not offered
    assert L.promotion_check("ckpt:m/1", 1640.0, 30.0, {"pikapro-sh@0.3.0": dict(games=20, score=0.45),
                             "pokeenv-sh@0.17.0": dict(games=20, score=0.55)}, lad)["offer"]
    assert not L.promotion_check("ckpt:m/1", 1420.0, 90.0, per, lad)["eligible"]   # SE too large
    assert not L.promotion_check("ckpt:m/1", 1370.0, 30.0, per, lad)["eligible"]   # within min gap of pokeenv-mbp
    hi = {"pikapro-sh@0.3.0": dict(games=20, score=1.0), "pokeenv-sh@0.17.0": dict(games=20, score=1.0)}
    c = L.promotion_check("ckpt:m/1", 2300.0, 150.0, hi, lad)
    assert not c["eligible"] and any("outside" in x for x in c["reasons"])
    assert L.above_top(2300.0, hi, lad) and not L.above_top(1420.0, per, lad)


# ---- fixed-rating fits with a growing ladder
def test_growing_ladder_keeps_ratings_and_shrinks_se(lad_path, tmp_path):
    lad = L.Ladder.load(lad_path)
    true = anchor_truth(lad)
    true.update({"ckpt:mockrun-u150": 1900.0, "ckpt:strong/300": 2050.0})
    sim = Sim(true, seed=1)
    out = str(tmp_path / "res.jsonl")
    run = make_run(tmp_path)
    run2 = make_run(tmp_path, "strong", 300, b"params-v2", where=".")
    before = lad.ratings()
    # the strong checkpoint against the anchors alone
    r_anchors = R.rate(f"run:{run2}@300", lad_path, games=60, batch=10, se_target=1.0, out=str(tmp_path / "a.jsonl"),
                       verbose=False, play=sim)
    assert r_anchors["extrapolated"]
    # promote the 1900 checkpoint (its rating fitted with every anchor held fixed), then rate again
    res = L.promote(f"run:{run}@150", lad_path, games=40, k_refs=3, band=(0.4, 1.0), max_se=200, out=out,
                    verbose=False, play=sim)
    assert res["promoted"] and res["ladder_after"].startswith("r1-")
    lad2 = L.Ladder.load(lad_path)
    assert {p: lad2.ratings()[p] for p in before} == before              # existing ratings never move
    rung = lad2.players[res["player"]]
    assert rung["ladder_version"] == res["ladder_before"] and rung["params_sha256"] == L.sha256_file(
        os.path.join(run, "elo", "params_150.msgpack"))
    assert all(c[3]["ladder"] == res["ladder_before"] for c in sim.calls[-3:])
    r_ladder = R.rate(f"run:{run2}@300", lad_path, games=60, batch=10, se_target=1.0, out=str(tmp_path / "b.jsonl"),
                      verbose=False, play=sim)
    assert res["player"] in r_ladder["vs"] and r_ladder["ladder"] == res["ladder_after"]
    assert r_ladder["se"] < r_anchors["se"]
    assert abs(r_ladder["elo"] - 2050) < 3 * r_ladder["se"]
    rows = results.load(str(tmp_path / "b.jsonl"))
    assert {r["ladder"] for r in rows} == {res["ladder_after"]}


def test_promote_refuses_out_of_band(lad_path, tmp_path):
    lad = L.Ladder.load(lad_path)
    sim = Sim(dict(anchor_truth(lad), **{"ckpt:mockrun-u150": 2600.0}), seed=2)
    run = make_run(tmp_path)
    res = L.promote(f"run:{run}@150", lad_path, games=20, out=str(tmp_path / "r.jsonl"), verbose=False, play=sim)
    assert not res["promoted"] and res["check"]["reasons"]
    assert L.Ladder.load(lad_path).version == lad.version
    n = len(sim.calls)
    res2 = L.promote(f"run:{run}@150", lad_path, games=20, out=str(tmp_path / "r.jsonl"), verbose=False, play=sim,
                     force=True)
    assert len(sim.calls) == n and res2["promoted"]                  # a rerun plays only the shortfall (none)
    assert L.Ladder.load(lad_path).players[res2["player"]]["forced"]


def test_rate_adaptive_stops_and_reports(lad_path, tmp_path):
    lad = L.Ladder.load(lad_path)
    sim = Sim(dict(anchor_truth(lad), **{"ckpt:random-d64x2-s0": 1420.0}), seed=3)
    out = str(tmp_path / "r.jsonl")
    res = R.rate("random:64x2:s0", lad_path, games=200, batch=10, se_target=45.0, out=out, verbose=False, play=sim)
    assert res["se_used"] <= 45.0 and res["session_games"] < 200 and res["stop"].startswith("SE")
    assert res["games"] == res["session_games"] == sum(v["games"] for v in res["vs"].values())
    assert len(res["vs"]) >= 2                                   # spread over more than one reference
    assert all(0.1 <= elo.expected_score(1420, lad.ratings()[p]) <= 0.9 for p in res["vs"])
    # budget stop, and a rerun reuses the file's games (no new games when the SE is already met)
    n_calls = len(sim.calls)
    res2 = R.rate("random:64x2:s0", lad_path, games=200, se_target=45.0, out=out, verbose=False, play=sim)
    assert len(sim.calls) == n_calls and res2["elo"] == pytest.approx(res["elo"])
    res3 = R.rate("random:64x2:s0", lad_path, games=20, se_target=1.0, out=str(tmp_path / "r3.jsonl"),
                  verbose=False, play=sim, estimate=1400.0)
    assert res3["session_games"] == 20 and res3["stop"].startswith("game budget")
    assert "WARNING" not in R.report(res3)


def test_rate_above_top_stops_and_warns(lad_path, tmp_path):
    lad = L.Ladder.load(lad_path)
    sim = Sim(dict(anchor_truth(lad), **{"ckpt:random-d64x2-s0": 3000.0}), seed=4)
    res = R.rate("random:64x2:s0", lad_path, games=200, batch=10, se_target=10.0, out=str(tmp_path / "r.jsonl"),
                 verbose=False, play=sim)
    assert res["extrapolated"] and "no reference in the band" in res["stop"] and res["session_games"] < 200
    assert "extrapolated" in R.report(res)


def test_consistency_alarm(lad_path, tmp_path):
    lad = L.Ladder.load(lad_path)
    sim = Sim(anchor_truth(lad), seed=5)
    out = str(tmp_path / "cal.jsonl")
    names = [v["anchor"] for v in lad.players.values()]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sim(a, b, 200, out=out)
    c = L.consistency(lad, results.load(out))
    assert all(abs(v["z"]) < 4 for v in c["players"].values())       # sampling noise only (origin noise included)
    for p, v in c["players"].items():                                # a ladder exactly at the free fit: no drift
        lad.doc["players"][p]["elo"] = v["free"]
    c = L.consistency(lad, results.load(out))
    assert not c["alarm"] and all(abs(v["drift"]) < 0.5 for v in c["players"].values())
    lad.doc["players"]["pikapro-sh@0.3.0"]["elo"] -= 150.0         # a fixed rating far from what the games say
    c = L.consistency(lad, results.load(out))
    assert c["alarm"] and c["players"]["pikapro-sh@0.3.0"]["z"] > 2


def test_records_carry_no_workspace_absolute_paths():
    from arena import server
    store_spec = f"run:{os.path.join(server.WORKSPACE, 'arena-ladder-store', 'x-u5-12345678')}@5"
    m = anchors.meta(store_spec)
    assert m["spec"] == "run:../arena-ladder-store/x-u5-12345678@5" and m["player"] == "ckpt:x-u5-12345678/5"
    assert anchors.meta("run:runs/a@3")["spec"] == "run:runs/a@3"
    assert anchors.record_path("/elsewhere/run") == "/elsewhere/run"


# ---- the pairing schedule
def test_schedule_deterministic_and_versioned(lad_path, tmp_path):
    a, b = pairings.generate("md_v1", 64, 0), pairings.generate("md_v1", 64, 0)
    assert a["pairs"] == b["pairs"] and pairings.generate("md_v1", 64, 1)["pairs"] != a["pairs"]
    assert len({frozenset(p) for p in a["pairs"]}) == 64 and all(x != y for x, y in a["pairs"])
    sch = pairings.Schedule.load(os.path.join(pairings.DIR, "md_v1-n64-s0.json"))
    assert [list(p) for p in sch.pairs] == a["pairs"]                 # the committed file is generate(md_v1, 64, 0)
    assert L.Ladder.load(L.DEFAULT_LADDER).schedule.id == sch.id and sch.id.startswith("md_v1-n64-s0-")
    assert set(sch.teams()) >= {t for p in sch.pairs for t in p}
    # next pairs: schedule order, skipping played ones, then the next cycle
    assert sch.next_pairs({}, 3) == [0, 1, 2]
    assert sch.next_pairs({0: 1, 2: 1}, 3) == [1, 3, 4]
    assert sch.next_pairs({i: 1 for i in range(64)}, 2) == [0, 1]
    assert sch.next_pairs({i: 1 for i in range(63)}, 2) == [63, 0]
    # the schedule is part of the ladder version; a changed file is refused
    lad = L.Ladder.load(lad_path)
    v = lad.version
    p2 = str(tmp_path / "p2.json")
    pairings.write(pairings.generate("md_v1", 16, 7), p2)
    v2 = lad.attach_pairings(p2)
    assert v2 != v and v2.startswith("r1-") and lad.schedule.id.startswith("md_v1-n16-s7-")
    lad.save()
    with open(p2, "a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="sha256"):
        L.Ladder.load(lad_path).schedule


def pairs_by_opponent(calls, player):
    per: dict = {}
    for pa, pb, _, extra, ids in calls:
        if pb == player or pa == player:
            per.setdefault(pa if pb == player else pb, []).extend(ids)
    return per


def test_ratings_share_the_schedule(lad_path, tmp_path):
    lad = L.Ladder.load(lad_path)
    sch = lad.schedule
    sim = Sim(dict(anchor_truth(lad), **{"ckpt:random-d64x2-s0": 1420.0, "ckpt:random-d64x2-s1": 1300.0}), seed=6)
    out_a, out_b = str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")
    for who, out in (("s0", out_a), ("s1", out_b)):
        R.rate(f"random:64x2:{who}", lad_path, games=40, se_target=1.0, out=out, verbose=False, play=sim,
               estimate=1400.0)
    for who in ("s0", "s1"):         # every player sees the same boards against an opponent, in schedule order
        per = pairs_by_opponent(sim.calls, f"ckpt:random-d64x2-{who}")
        assert per and all(ids == list(range(len(ids))) for ids in per.values())
    rows = results.load(out_a)
    assert all(r["pairing"] == sch.id and r["pair"] is not None and r["ladder"] == lad.version for r in rows)
    assert sum(r["pair"] == 0 for r in rows if "pikapro-mbp@0.3.0" in (r["p1"]["player"], r["p2"]["player"])) in (0, 2)
    # a re-rate into the same file continues with the next unplayed pairs
    R.rate("random:64x2:s0", lad_path, games=20, se_target=1.0, out=out_a, verbose=False, play=sim)
    per = pairs_by_opponent(sim.calls, "ckpt:random-d64x2-s0")
    assert all(ids == list(range(len(ids))) for ids in per.values())
    # fixed opponents use the schedule too, and promote starts the frozen copy at pair 0
    sim.calls.clear()
    R.rate("random:64x2:s1", lad_path, games=6, opponents=["pikapro-sh"], out=str(tmp_path / "c.jsonl"),
           verbose=False, play=sim)
    assert sim.calls[0][4] == [0, 1, 2] and sim.calls[0][2] == 6


# ---- the team-pair cluster bootstrap
def test_fit_one_matches_fit_with_fixed():
    rng = np.random.default_rng(0)
    refs = {"a": 1100.0, "b": 1400.0, "c": 1700.0}
    games = [("x", o, float(rng.random() < 0.5)) if k % 2 else (o, "x", float(rng.random() < 0.5))
             for k, o in enumerate(rng.choice(list(refs), 60))]
    f = elo.fit_with_fixed(games, refs)
    W = np.array([sum(s if a == "x" else 1 - s for a, b, s in games if o in (a, b)) for o in refs])
    N = np.array([sum(o in (a, b) for a, b, s in games) for o in refs], float)
    r, se = elo.fit_one(list(refs.values()), W, N)
    assert r == pytest.approx(f["ratings"]["x"], abs=1e-6) and se == pytest.approx(f["se"]["x"], abs=1e-6)
    rb, _ = elo.fit_one(list(refs.values()), np.stack([W, W]), np.stack([N, N]))       # vectorised over resamples
    assert rb.shape == (2,) and rb[1] == pytest.approx(r)


def sim_clusters(rng, true, refs, n_pairs, pair_sd):
    cl = []
    for o, ro in refs.items():
        for k in range(n_pairs):
            x = (true - ro) / elo.SCALE + rng.normal(0.0, pair_sd)
            s = float((rng.random(2) < 1.0 / (1.0 + np.exp(-x))).sum())
            cl.append((o, ("pair", "sim", k), s, 2))
    return cl


def test_bootstrap_planted_pair_effect_covers_truth():
    """Each board shifts the player's log-odds by N(0, 2), shared by its two seat-games: the binomial SE
    understates the spread (here by ~20 %), the team-pair bootstrap does not."""
    refs = {"r1": 1200.0, "r2": 1400.0, "r3": 1600.0}
    true, sd, n_pairs = 1450.0, 2.0, 12
    rng = np.random.default_rng(1)
    # the target: the rating that fits the marginal (board-averaged) expected scores
    z = rng.normal(0.0, sd, 400_000)
    pbar = np.array([np.mean(1.0 / (1.0 + np.exp(-((true - ro) / elo.SCALE + z)))) for ro in refs.values()])
    target, _ = elo.fit_one(list(refs.values()), pbar * 1e6, np.full(3, 1e6))
    est, se, seb = [], [], []
    for rep in range(400):
        b = L.bootstrap(sim_clusters(rng, true, refs, n_pairs, sd), refs, 200, seed=rep)
        est.append(b["elo"])
        se.append(b["se"])
        seb.append(b["se_boot"])
    est, se, seb = map(np.array, (est, se, seb))
    assert seb.mean() > 1.15 * se.mean()                                    # the pair effect is seen
    assert abs(seb.mean() / est.std() - 1.0) < 0.2                          # and sized right
    cov_boot = np.mean(np.abs(est - target) <= 1.96 * seb)
    cov_an = np.mean(np.abs(est - target) <= 1.96 * se)
    assert 0.9 <= cov_boot <= 0.99 and cov_an < cov_boot - 0.03
    # no pair effect: the two agree
    b0 = [L.bootstrap(sim_clusters(rng, true, refs, n_pairs, 0.0), refs, 200, seed=r) for r in range(100)]
    ratio = np.mean([b["se_boot"] for b in b0]) / np.mean([b["se"] for b in b0])
    assert 0.85 < ratio < 1.15


def test_stopping_rule_uses_the_bootstrap_se(lad_path, tmp_path):
    lad = L.Ladder.load(lad_path)
    sim = Sim(dict(anchor_truth(lad), **{"ckpt:random-d64x2-s0": 1420.0}), seed=7, pair_sd=1.5)
    res = R.rate("random:64x2:s0", lad_path, games=400, batch=10, se_target=45.0, out=str(tmp_path / "r.jsonl"),
                 verbose=False, play=sim)
    assert res["stop"].startswith("SE") and "bootstrap" in res["stop"]
    assert res["se_used"] == max(res["se_boot"], res["se"]) <= 45.0 and res["clusters"] == res["games"] // 2
    # a fit with the target met analytically but not by the bootstrap does not stop
    rows = results.load(str(tmp_path / "r.jsonl"))
    f = L.fit_rating("ckpt:random-d64x2-s0", rows, lad.ratings())
    assert f["se_used"] == res["se_used"]
    # no variation in the outcomes (all wins): the bootstrap SE is 0, the floor keeps the analytic (prior) SE
    wins = [dict(ok=True, p1={"player": "x"}, p2={"player": "pikapro-random@0.3.0"}, winner="p1", tie=False,
                 pairing="s", pair=k // 2) for k in range(10)]
    f = L.fit_rating("x", wins, lad.ratings())
    assert f["se_boot"] == 0.0 and f["se_used"] == f["se"] > 100.0


def test_calibrate_paired_plays_the_schedule(lad_path, tmp_path):
    from arena import calibrate
    lad = L.Ladder.load(lad_path)
    sim = Sim(anchor_truth(lad), seed=8)
    out = str(tmp_path / "cal.jsonl")
    names = ["pikapro-random", "pikapro-mbp", "pikapro-sh"]
    calibrate.run_round_robin(names, 4, "md_v1", 0, 0, out, schedule=lad.schedule, play=sim)
    calibrate.run_round_robin(names, 2, "md_v1", 0, 0, out, schedule=lad.schedule, play=sim)   # resumes
    assert len(sim.calls) == 6 and all(c[4] == [0, 1, 2, 3] for c in sim.calls[:3])
    assert all(c[4] == [4, 5] and c[3]["pairing"] == lad.schedule.id for c in sim.calls[3:])
    d = calibrate.fit_anchors(results.load(out), "pikapro-random@0.3.0", 1000.0)
    assert d["n_games"] == 3 * 12 and d["ratings"]["pikapro-random@0.3.0"]["elo"] == 1000.0
