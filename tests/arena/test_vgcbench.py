"""The VGC-Bench BC anchor (arena/runners/vgcbench_runner.py) and the recomputable anchor block (arena/anchor_fit.py).

Fast; no torch in the main env. The one test that loads the checkpoint runs it in arena-venvs/vgcbench and is skipped
when that venv or the pinned clone / model is missing (arena/setup_vgcbench.sh).
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys

import pytest

from arena import anchor_fit, anchors, elo, ladder as L, results

ARENA = os.path.dirname(os.path.abspath(anchors.__file__))
RUNNERS = os.path.join(ARENA, "runners")
R2_RESULTS = "ladder_v2/results_calibrate_paired.jsonl"


def _runner():
    sys.path.insert(0, RUNNERS)
    try:
        import vgcbench_runner
    finally:
        sys.path.remove(RUNNERS)
    return vgcbench_runner


def test_runner_imports_without_torch_and_pins_match_setup():
    vr = _runner()
    setup = open(os.path.join(ARENA, "setup_vgcbench.sh")).read()
    assert f"VGCBENCH_COMMIT={vr.VGCBENCH_COMMIT}" in setup
    assert f"MODEL_SHA256={vr.MODEL_SHA256}" in setup
    v = anchors.meta("vgcbench-bc")
    assert v["player"] == "vgcbench-bc@d79f953-bc100-57f5edca"
    assert vr.VGCBENCH_COMMIT.startswith("d79f953") and vr.MODEL_SHA256.startswith("57f5edca")
    assert anchors.ANCHORS["vgcbench-bc"] == ("vgcbench", "sample")


def test_vocab_maps_unknown_ids_to_the_unknown_entry_and_counts():
    vr = _runner()
    v = vr._Vocab(["null", "", "noability", "intimidate", "intimidate"], "abilities")
    assert v.index("intimidate") == 3                       # first occurrence, as list.index
    assert v.index("auraguard") == 0 and v.index("specialorder") == 0
    assert v.index("auraguard") == 0
    assert dict(v.misses) == {"auraguard": 2, "specialorder": 1}
    assert len(v) == 5                                      # the embedding size is unchanged
    assert vr._Vocab(["null", "", "unknown_item", "x"], "items").index("newitem") == 2
    assert vr._Vocab(["no move", "a"], "moves").index("newmove") == 0


def test_results_carry_optional_side_keys_only_when_reported():
    ev = dict(room="r", side="p1", won=True, finished=True, tie=False, team_ok=True, vocab_unknown=2, decision_ms=3.1)
    ev2 = dict(room="r", side="p2", won=False, finished=True, tie=False, team_ok=True)
    row = results.merge(ev, ev2, {"player": "a"}, {"player": "b"})
    assert row["p1"]["vocab_unknown"] == 2 and row["p1"]["decision_ms"] == 3.1
    assert "vocab_unknown" not in row["p2"]


def test_committed_ladder_anchor_block_is_recomputable():
    """The committed ladder's anchor ratings are reproduced exactly by a from-scratch refit of committed games."""
    lad = L.Ladder.load(L.DEFAULT_LADDER)
    if "anchor_fit" in lad.doc:
        block, _ = anchor_fit.rebuild(lad)
        assert anchor_fit.compare(lad.players, block) == []
    else:   # r2: no anchor_fit block yet; its anchors are the joint fit of the paired calibration
        block, _ = anchor_fit.rebuild(lad, [R2_RESULTS])
        assert anchor_fit.compare(lad.players, block, fields=("elo", "se", "games")) == []


def test_ladder_anchors_cli_check(capsys):
    lad = L.Ladder.load(L.DEFAULT_LADDER)
    argv = ["anchors"] if "anchor_fit" in lad.doc else ["anchors", "--results", os.path.join(ARENA, R2_RESULTS)]
    assert L.main(argv) == 0
    assert "reproduced exactly" in capsys.readouterr().out


def _synthetic_rows(players, truth, n_pairs=12, rounds=2, seed=0, pairing="sched"):
    rng = random.Random(seed)
    rows = []
    for _ in range(rounds):
        for i, a in enumerate(players):
            for b in players[i + 1:]:
                for pair in range(n_pairs):
                    for p1, p2 in ((a, b), (b, a)):
                        w = rng.random() < elo.expected_score(truth[p1], truth[p2])
                        rows.append(dict(schema=1, ok=True, tie=False, winner="p1" if w else "p2", pairing=pairing,
                                         pair=pair, p1={"player": p1}, p2={"player": p2}))
    return rows


def test_fit_block_is_order_independent_and_matches_elo_fit():
    names = anchor_fit.anchor_players()
    ps = sorted(names)[:4]
    origin = {ps[0]: 1000.0}
    truth = {p: 1000.0 + 150 * i for i, p in enumerate(ps)}
    rows = _synthetic_rows(ps, truth)
    rows.append(dict(rows[0], pairing="other"))            # off-schedule: ignored
    rows.append(dict(rows[1], ok=False))                     # not ok: ignored
    a = anchor_fit.fit_block(rows, origin, "sched", n_boot=50)
    shuffled = rows[:]
    random.Random(1).shuffle(shuffled)
    assert anchor_fit.fit_block(shuffled, origin, "sched", n_boot=50) == a
    f = elo.fit(results.bt_games([r for r in rows if r["ok"] and r["pairing"] == "sched"]), origin)
    for p in ps:
        assert a[p]["elo"] == round(f["ratings"][p], 1) and a[p]["se"] == round(f["se"][p], 1)
        assert a[p]["source"] == "anchor_fit" and "added" not in a[p]
    assert a[ps[0]]["se_boot"] == 0.0 and all(a[p]["se_boot"] > 0 for p in ps[1:])


def test_write_then_check_round_trip_and_shift(tmp_path):
    """Adding an anchor = appending its games and refitting everything; the result checks exactly."""
    lad_path = tmp_path / "ladder.json"
    shutil.copy(L.DEFAULT_LADDER, lad_path)
    lad = L.Ladder.load(str(lad_path))
    new = "vgcbench-bc@d79f953-bc100-57f5edca"
    # start from the anchors without vgcbench-bc, refitted from the r2 games alone
    lad.doc["players"].pop(new, None)
    lad.doc.pop("anchor_fit", None)
    block, _ = anchor_fit.rebuild(lad, [R2_RESULTS])
    lad.doc["players"] = block
    sched = lad.doc["pairings"]["id"]
    r = lad.ratings()
    truth = dict(r, **{new: 1450.0})
    rng = random.Random(3)
    rows = []
    for ref in r:
        for pair in range(16):
            for p1, p2 in ((ref, new), (new, ref)):
                w = rng.random() < elo.expected_score(truth[p1], truth[p2])
                rows.append(dict(schema=1, ok=True, tie=False, winner="p1" if w else "p2", pairing=sched, pair=pair,
                                 p1={"player": p1}, p2={"player": p2}))
    extra = tmp_path / "results_new.jsonl"
    results.append(str(extra), rows)
    files = [R2_RESULTS, str(extra)]
    rev = lad.doc["rev"]
    shift = anchor_fit.write(lad, files)
    lad.save()
    lad2 = L.Ladder.load(str(lad_path))
    assert lad2.doc["rev"] == rev + 1 and new in lad2.players and shift[new] is None
    assert all(abs(d) < 15 for p, d in shift.items() if d is not None)      # existing anchors move a little
    assert lad2.players["pikapro-random@0.3.0"]["elo"] == 1000.0
    block, _ = anchor_fit.rebuild(lad2)
    assert anchor_fit.compare(lad2.players, block) == []
    # a changed results file is caught by its sha256
    with open(extra, "a") as f:
        f.write(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="sha256"):
        anchor_fit.rebuild(lad2)


def test_rate_skips_references_without_a_venv(tmp_path, monkeypatch):
    lad = L.Ladder.load(L.DEFAULT_LADDER)
    monkeypatch.setattr(anchors, "VENVS", str(tmp_path))
    assert not any(lad.playable(p) for p in lad.players)
    (tmp_path / "pikapro" / "bin").mkdir(parents=True)
    (tmp_path / "pikapro" / "bin" / "python").write_text("")
    assert {p for p in lad.players if lad.playable(p)} == {p for p in lad.players if p.startswith("pikapro")}


VENV_PY = os.path.join(anchors.VENVS, "vgcbench", "bin", "python")


@pytest.mark.skipif(not os.path.exists(VENV_PY), reason="arena-venvs/vgcbench missing (arena/setup_vgcbench.sh)")
def test_checkpoint_loads_strictly_in_its_venv():
    vr = _runner()
    if not (os.path.exists(vr.MODEL) and os.path.isdir(vr.VGCBENCH_DIR)):
        pytest.skip("vgc-bench clone or model missing (arena/setup_vgcbench.sh)")
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import vgcbench_runner as R; "
            "_, pol, voc = R.load_vgcbench(); "
            "print(json.dumps(dict(params=sum(p.numel() for p in pol.parameters()), "
            "vocab={k: len(v) for k, v in voc.items()}, aura=voc['abilities'].index('auraguard'))))")
    out = subprocess.run([VENV_PY, "-I", "-c", code, RUNNERS], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    d = json.loads(out.stdout.strip().splitlines()[-1])
    assert d == {"params": 2941335, "vocab": {"abilities": 322, "items": 586, "moves": 955}, "aura": 0}
