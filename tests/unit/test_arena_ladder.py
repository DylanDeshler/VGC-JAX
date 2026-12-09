"""arena/ladder.py and adaptive arena/rate.py: fast, no server (matches are simulated from known strengths)."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from arena import anchors, elo, ladder as L, rate as R, results


@pytest.fixture
def lad_path(tmp_path, monkeypatch):
    store = tmp_path / "store"
    monkeypatch.setenv("ARENA_LADDER_STORE", str(store))
    lad = L.Ladder.from_anchor_ratings()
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
    """Stands in for anchors.play_match: outcomes drawn from true Elo strengths by player identity."""

    def __init__(self, true: dict, seed=0):
        self.true, self.rng, self.calls = dict(true), np.random.default_rng(seed), []

    def strength(self, player):
        for k, v in self.true.items():
            if player == k or player.startswith(k):
                return v
        raise KeyError(player)

    def __call__(self, a, b, games, pool="md_v1", port=0, seed=0, out=None, work=None, verbose=False, extra=None):
        pa, pb = anchors.meta(a)["player"], anchors.meta(b)["player"]
        self.calls.append((pa, pb, games, dict(extra or {})))
        p = elo.expected_score(self.strength(pa), self.strength(pb))
        rows = []
        for k in range(games):
            a_wins = self.rng.random() < p
            p1, p2 = (pa, pb) if k % 2 == 0 else (pb, pa)
            winner = "p1" if (a_wins == (p1 == pa)) else "p2"
            rows.append(dict(schema=1, ok=True, p1={"player": p1}, p2={"player": p2}, winner=winner, tie=False,
                             pool=pool, **(extra or {})))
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
    from arena import calibrate
    assert lad.ratings() == calibrate.load_anchor_ratings()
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
    assert all(c[3] == {"ladder": res["ladder_before"]} for c in sim.calls[-3:])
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
    assert res["se"] <= 45.0 and res["session_games"] < 200 and res["stop"].startswith("SE")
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
