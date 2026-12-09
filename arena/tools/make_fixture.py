"""Build the policy client's unit-test fixture from oracle battles (arena/tools/gen_views.js output with snapshots).

    PS_ROOT=../ps-server node arena/tools/gen_views.js --n 4 --seed 7 --legal 1 --out /tmp/views_fx.jsonl
    MEM_CAP_GB=10 bash scripts/memguard.sh uv run python -m arena.tools.make_fixture /tmp/views_fx.jsonl

Writes tests/fixtures/arena/views.jsonl.zst (the battles without snapshots: protocol logs, requests, protocol.js
events, legal pairs) and tests/fixtures/arena/ref_obs.npz: the engine's observation of PS's omniscient state at each
(battle, side, decision) in replay order (arena/tools/diff_obs.py reference), restricted to battles whose tracker
observation already matches it exactly (the hidden-information cases diff_obs reports are excluded on purpose:
the fixture pins regressions, the differential run measures the rest). Expectations come from PS + the engine's
observe, never by hand.
"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "tests", "fixtures", "arena")


def main(argv=None):
    import jax
    import zstandard
    from arena.policy import protocol as P
    from arena.policy.tracker import Tracker
    from arena.tools import diff_obs as D
    path = (argv or sys.argv[1:])[0]
    eng = D.Engine(True)
    keep, arrays = [], {}
    for bi, line in enumerate(open(path)):
        b = json.loads(line)
        ok, arr = True, {}
        for p, side in enumerate(("p1", "p2")):
            trk = Tracker(side, b["teams"][p], closed_sheets=True)
            for d in b["decisions"]:
                trk.feed_many(P.player_view(d["log"], side))
                req = d["requests"][p]
                if req is None:
                    continue
                trk.on_request(req)
                if req.get("wait"):
                    continue
                mk, _ = trk.masks()
                o_t = jax.device_get(eng.obs(trk.state(), p, mk))
                o_r = jax.device_get(eng.ref_obs(D.reference_state(eng, b, d, trk), p))
                for f in o_r.__dataclass_fields__:
                    r = np.asarray(getattr(o_r, f))
                    ok &= bool(np.array_equal(np.asarray(getattr(o_t, f)), r))
                    arr[f"{len(keep)}/{side}/{d['k']}/{f}"] = r
        if ok:
            ident = [d["snap"]["ident"] for d in b["decisions"] if d.get("snap")][-1]
            keep.append({k: v for k, v in b.items()} | {"ident": ident, "decisions": [{k: v for k, v in d.items() if k != "snap"}
                                                                       for d in b["decisions"]]})
            arrays.update(arr)
        print(f"battle {bi}: {'kept' if ok else 'skipped (tracker != reference somewhere)'}")
    os.makedirs(OUT, exist_ok=True)
    raw = "".join(json.dumps(b) + "\n" for b in keep).encode()
    with open(os.path.join(OUT, "views.jsonl.zst"), "wb") as f:
        f.write(zstandard.ZstdCompressor(level=19).compress(raw))
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    with open(os.path.join(OUT, "ref_obs.npz"), "wb") as f:
        f.write(buf.getvalue())
    print(f"{len(keep)} battles, {len(arrays)} arrays -> {OUT}")


if __name__ == "__main__":
    main()
