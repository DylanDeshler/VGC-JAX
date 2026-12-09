"""Build the policy client's unit-test fixture from oracle battles (arena/tools/gen_views.js output with snapshots).

    PS_ROOT=../ps-server node arena/tools/gen_views.js --n 4 --seed 7 --legal 1 --out /tmp/views_fx.jsonl
    MEM_CAP_GB=10 bash scripts/memguard.sh uv run python -m arena.tools.make_fixture /tmp/views_fx.jsonl \
        [--battles 0,3 --extra /tmp/views_probe.jsonl:2,5,16]

Writes tests/fixtures/arena/views.jsonl.zst (the battles without snapshots: protocol logs, requests, protocol.js
events, legal pairs) and tests/fixtures/arena/ref_obs.npz: the engine's observation of PS's omniscient state at each
(battle, side, decision) in replay order (arena/tools/diff_obs.py reference), restricted to battles whose tracker
observation already matches it exactly (the hidden-information cases diff_obs reports are excluded on purpose:
the fixture pins regressions, the differential run measures the rest). Expectations come from PS + the engine's
observe, never by hand. tests/fixtures/arena/ref_bel.npz: the reference Bo1 belief chain of each kept battle
(arena/tools/belief_parity.py: belief_step on the engine states of PS's snapshots, skeleton posterior `p` and SP
marginals `sp` per (battle, side, decision)) for the client belief parity test.
"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "tests", "fixtures", "arena")


def _sources(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("views")
    ap.add_argument("--battles", default="", help="battle indices of VIEWS to consider (default: all)")
    ap.add_argument("--extra", action="append", default=[], help="FILE:i,j,... more battles from another views file")
    a = ap.parse_args(argv)
    srcs = [(a.views, {int(x) for x in a.battles.split(",") if x} or None)]
    for e in a.extra:
        f, _, idx = e.rpartition(":")
        srcs.append((f, {int(x) for x in idx.split(",") if x}))
    for f, sel in srcs:
        for bi, line in enumerate(open(f)):
            if sel is None or bi in sel:
                yield f"{f}:{bi}", json.loads(line)


def ref_beliefs(eng, b, step, init):
    """The reference belief chain of one battle (arena/tools/belief_parity.py): {side: {k: (p, sp)}}."""
    import jax
    import jax.numpy as jnp
    from arena.policy import protocol as P
    from arena.policy.tracker import Tracker
    from arena.tools import belief_parity as BP
    from arena.tools import diff_obs as D
    from vgcjax.env.obs import APPARENT_SPECIES as APPARENT
    from vgcjax.interop.team import team_from_sets
    true_species = APPARENT[np.asarray(team_from_sets(b["team_sets"]).species)]   # train/envs.py: apparent
    out = {}
    for p, side in enumerate(("p1", "p2")):
        trk = Tracker(side, b["teams"][p], closed_sheets=True)
        br, prev, prev_n, out[side] = None, None, 0, {}
        for d in b["decisions"]:
            trk.feed_many(P.player_view(d["log"], side))
            req = d["requests"][p]
            if req is None:
                continue
            trk.on_request(req)
            ref = D.reference_state(eng, b, d, trk)
            ref.events.step_start[...] = prev_n
            prev_n = len(trk.records)
            ref = jax.tree_util.tree_map(jnp.asarray, ref)
            br = init(jnp.asarray(true_species[1 - p], jnp.int32)) if br is None else \
                step(br, prev, ref, jnp.asarray(p, jnp.int32))
            prev = ref
            bn = jax.device_get(br)
            out[side][d["k"]] = (BP._probs(bn).astype(np.float32), np.asarray(bn.sp, np.float32))
    return out


def main(argv=None):
    import jax
    import jax.numpy as jnp
    import zstandard
    from arena.policy import belief as AB
    from arena.policy import protocol as P
    from arena.policy.tracker import Tracker
    from arena.tools import diff_obs as D
    from vgcjax.agent import belief as BL
    eng = D.Engine(True)
    pri = AB.load_priors()
    step = jax.jit(AB.belief_step_fn(pri=pri, cfg=eng.cfg))
    init = jax.jit(lambda sp: BL.init(pri, sp))
    keep, arrays, bel = [], {}, {}
    for bi, b in _sources(argv if argv is not None else sys.argv[1:]):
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
            for side, ks in ref_beliefs(eng, b, step, init).items():
                for k, (pp, sp) in ks.items():
                    bel[f"{len(keep)}/{side}/{k}/p"], bel[f"{len(keep)}/{side}/{k}/sp"] = pp, sp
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
    buf = io.BytesIO()
    np.savez_compressed(buf, **bel)
    with open(os.path.join(OUT, "ref_bel.npz"), "wb") as f:
        f.write(buf.getvalue())
    print(f"{len(keep)} battles, {len(arrays)} arrays -> {OUT}")


if __name__ == "__main__":
    main()
