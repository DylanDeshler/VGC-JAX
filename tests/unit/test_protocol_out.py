"""train/dash/protocol_out.py: engine PublicEvents records -> PS protocol lines, round-tripped through
oracle/lib/protocol.js reduce() on oracle-generated battles (fixture: tests/fixtures/dash/oracle_events.json.gz, built
by tests/fixtures/dash/make_oracle_events.py from `oracle.js gen --events` traces; expectations come from PS)."""
import gzip
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from train.dash import protocol_out as PO

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIX = os.path.join(ROOT, "tests", "fixtures", "dash")


def _battles():
    with gzip.open(os.path.join(FIX, "oracle_events.json.gz"), "rt") as f:
        return json.load(f)["battles"]


def _reduce(cases):
    r = subprocess.run(["node", os.path.join(FIX, "reduce_lines.js")], input=json.dumps(dict(cases=cases)),
                       capture_output=True, text=True, timeout=120, check=True)
    return json.loads(r.stdout)


def _norm(rec):
    return {k: rec.get(k) for k in ("kind", "actor", "target", "move", "v1", "v2", "flags")}


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_round_trip_oracle_battles():
    cases, expect = [], []
    for b in _battles():
        names = [[b["names"][s][i] if i >= 0 else "" for i in b["brought"][s]] for s in range(2)]
        species = [[b["species"][s][i] if i >= 0 else "" for i in b["brought"][s]] for s in range(2)]
        w = PO.Writer(names, species)
        for d in b["decisions"]:
            lines = w.lines(d["events"])
            w.end_step()
            cases.append(dict(names=names, lines=lines))
            expect.append(d["events"])
    got = _reduce(cases)
    n_rec = sum(len(e) for e in expect)
    kinds = {r["kind"] for e in expect for r in e}
    bad = [(i, c["lines"], e, g) for i, (c, e, g) in enumerate(zip(cases, expect, got))
           if not isinstance(g, list) or [_norm(x) for x in g] != [_norm(x) for x in e]]
    assert not bad, f"{len(bad)} / {len(cases)} decisions differ; first: {bad[0]}"
    assert n_rec > 10000 and len(kinds) >= 20, (n_rec, sorted(kinds))


def test_constants_match_engine():
    from harness import events as HE
    from vgcjax.battle import events as EV
    assert PO.KINDS == EV.KINDS and PO.EFFECT_KINDS == EV.EFFECT_KINDS
    for name in [n for n in dir(EV) if n.startswith("F_")]:
        assert getattr(PO, name) == getattr(EV, name), name
    from vgcjax.data import ids
    for e in range(ids.NEFFECT + 2):
        assert PO.effect_name(e) == HE.effect_name(e)


def test_decode_matches_engine_events():
    """decode() == harness/events.py engine_events on raw rows (a stub state carrying a ring of records)."""
    from types import SimpleNamespace

    from harness import events as HE
    from vgcjax.battle import events as EV
    from vgcjax.data import ids
    rng = np.random.default_rng(0)
    rows = []
    for kind in range(1, len(EV.KINDS)):
        for _ in range(6):
            mv = int(rng.integers(0, ids.NEFFECT)) if EV.KINDS[kind] in EV.EFFECT_KINDS else int(rng.integers(0, len(ids.MOVES)))
            v1 = int(rng.integers(-1, 300))
            rows.append([3, kind, int(rng.integers(-1, 8)), int(rng.integers(-1, 8)), mv, v1, int(rng.integers(0, 4)),
                         int(rng.integers(0, 16))])
    for i in range(0, len(rows), 64):
        chunk = np.asarray(rows[i:i + 64], np.int16)
        buf = np.zeros((64, 8), np.int16)
        buf[:len(chunk)] = chunk
        st = SimpleNamespace(events=SimpleNamespace(buf=buf, count=len(chunk), step_start=0))
        want, ov = HE.engine_events(st)
        got, ov2 = PO.decode_step(buf, len(chunk))
        assert ov == ov2
        assert [{k: v for k, v in g.items() if k != "t"} for g in got] == want


def test_header_and_end():
    h = PO.battle_header(["learner", "opponent"], [["garchomp", "incineroar", "", "", "", ""], ["kingambit"] * 1])
    assert "|teamsize|p1|2" in h and h[-1] == "|start|" and "|teampreview|4" in h
    assert any(x.startswith("|poke|p2|") for x in h)
    assert PO.battle_end(1, ["a", "b"]) == ["|win|b"] and PO.battle_end(None, ["a", "b"]) == ["|tie|"]
