"""arena/: Bradley-Terry fit with fixed players, results parsing, runner team checks (fast, no server)."""
from __future__ import annotations

import importlib.util
import json
import math
import os

import numpy as np
import pytest

from arena import elo, results

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _synthetic(true, n_per_pair, seed=0):
    rng = np.random.default_rng(seed)
    names = sorted(true)
    games = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            p = elo.expected_score(true[a], true[b])
            for k in range(n_per_pair):
                won = rng.random() < p
                games.append((a, b, 1.0) if k % 2 == 0 and won else (a, b, 0.0) if k % 2 == 0 else
                             (b, a, 0.0) if won else (b, a, 1.0))
    return games


def test_fit_recovers_ratings_and_holds_fixed():
    true = {"rand": 1000.0, "mbp": 1250.0, "sh": 1500.0, "x": 1100.0}
    games = _synthetic(true, 2000)
    fit = elo.fit(games, {"rand": 1000.0})
    assert fit["ratings"]["rand"] == 1000.0 and fit["se"]["rand"] == 0.0
    for p, r in true.items():
        assert abs(fit["ratings"][p] - r) < 4 * max(fit["se"][p], 1.0), (p, fit["ratings"][p], fit["se"][p])
    assert fit["games"]["sh"] == 3 * 2000


def test_fit_matches_train_elo_single_anchor():
    """Same model as train/elo.py when one player is fixed at 0 (prior centred on it). train/elo.py re-anchors after
    each joint diagonal-Newton step, which leaves it a fraction of an Elo off the exact penalised optimum that the
    arena's full-Newton solve reaches, hence the 1-Elo tolerance."""
    from train.elo import EloBook

    games = _synthetic({"random": 0.0, "heuristic": 300.0, "u1": 150.0}, 200, seed=3)
    book = EloBook.__new__(EloBook)
    book.games = [dict(a=a, b=b, wins=s, draws=0.0, games=1.0) for a, b, s in games]
    ref = book.fit()
    ours = elo.fit(games, {"random": 0.0})["ratings"]
    for p in ref:
        assert abs(ref[p] - ours[p]) < 1.0, (p, ref[p], ours[p])


def test_fit_with_fixed_anchors_do_not_move():
    anchors = {"rand": 1000.0, "sh": 1400.0}
    true = dict(anchors, ckpt=1200.0)
    games = [g for g in _synthetic(true, 3000, seed=1) if "ckpt" in g[:2]]
    games += [("rand", "sh", 1.0)] * 50  # anchor-vs-anchor games are ignored by fit_with_fixed
    fit = elo.fit_with_fixed(games, anchors)
    assert fit["ratings"]["rand"] == 1000.0 and fit["ratings"]["sh"] == 1400.0
    assert abs(fit["ratings"]["ckpt"] - 1200.0) < 4 * fit["se"]["ckpt"]
    assert 0 < fit["se"]["ckpt"] < 20


def test_fit_with_fixed_needs_anchor_games():
    with pytest.raises(ValueError):
        elo.fit_with_fixed([("a", "b", 1.0)], {"rand": 1000.0})
    with pytest.raises(ValueError):
        elo.fit([("a", "b", 1.0)], {})


def test_fit_one_sided_stays_finite():
    fit = elo.fit([("sh", "rand", 1.0)] * 30, {"rand": 1000.0})
    assert math.isfinite(fit["ratings"]["sh"]) and fit["ratings"]["sh"] > 1000.0


def _ev(side, won, room="battle-x-1", tie=False, finished=True, team_ok=True, **kw):
    return dict(event="game", room=room, team_id=f"t{side}", team_ok=team_ok, side=side, won=won, tie=tie,
                finished=finished, turns=7, invalid=0, unavailable=0, fallbacks=0, unknown_lines=0, **kw)


MA = {"player": "A@1", "anchor": "A", "version": "a==1"}
MB = {"player": "B@2", "anchor": "B", "version": "b==2"}


def test_merge_seats_and_winner():
    r = results.merge(_ev("p2", True), _ev("p1", False), MA, MB, pool="md_v1")
    assert r["ok"] and r["winner"] == "p2" and not r["tie"]
    assert r["p2"]["player"] == "A@1" and r["p1"]["player"] == "B@2" and r["p2"]["team_id"] == "tp2"
    assert results.bt_games([r]) == [("B@2", "A@1", 0.0)]


@pytest.mark.parametrize("c,a,note", [
    (_ev("p1", True), _ev("p2", True), "winner disagreement"),
    (_ev("p1", True), _ev("p2", False, finished=False), "unfinished"),
    (_ev("p1", True, team_ok=False), _ev("p2", False), "team check failed"),
    (_ev("p1", True), _ev("p2", False, room="battle-x-2"), "side/room mismatch"),
    (_ev("p1", True), _ev("p1", False), "side/room mismatch"),
])
def test_merge_flags_bad_games(c, a, note):
    r = results.merge(c, a, MA, MB)
    assert not r["ok"] and r["note"] == note
    assert results.bt_games([r]) == []


def test_merge_tie_and_roundtrip(tmp_path):
    r = results.merge(_ev("p1", None, tie=True), _ev("p2", None, tie=True), MA, MB)
    assert r["ok"] and r["tie"] and r["winner"] is None
    path = str(tmp_path / "results.jsonl")
    results.append(path, [r, results.merge(_ev("p1", True, room="b2"), _ev("p2", False, room="b2"), MA, MB)])
    rows = results.load(path)
    assert results.bt_games(rows) == [("A@1", "B@2", 0.5), ("A@1", "B@2", 1.0)]
    s = results.summary(rows)
    assert s["totals"]["games"] == 2 and s["pairs"]["A@1 vs B@2"] == dict(games=2, p1_wins=1, ties=1)
    with open(path, "a") as f:
        f.write(json.dumps(dict(r, schema=99)) + "\n")
    with pytest.raises(ValueError):
        results.load(path)


def test_runner_species_match():
    spec = importlib.util.spec_from_file_location("arena_runner_common", os.path.join(ROOT, "arena/runners/common.py"))
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    packed = ("Floette-Eternal||Floettite|FlowerVeil|Moonblast|Modest|||F|||50|]Charizard||CharizarditeY|Blaze|HeatWave"
              "|Timid|||M|||50|]Urshifu-Rapid-Strike||FocusSash|UnseenFist|SurgingStrikes|Jolly|||M|||50|")
    assert common.species_match(packed, ["Floette-Eternal, L50, F", "Charizard, L50, M", "Urshifu-*, L50, M"])
    assert common.species_match(packed, ["floettemega", "charizardmegay", "urshifurapidstrike"])  # poke-env ids
    assert not common.species_match(packed, ["Floette-Eternal, L50, F", "Charizard, L50, M", "Garchomp, L50"])
    assert common.poke_lines("|poke|p1|Charizard, L50, M|\n|poke|p2|Garchomp, L50|\n", "p2") == ["Garchomp, L50"]
