"""Bo1 belief parity of the policy client (arena/policy) with the trainer's belief, on oracle battles
(arena/tools/gen_views.js output with snapshots).

For each battle and side, two belief chains run the same jitted vgcjax/agent/tracker.py belief_step
(arena/policy/belief.py: the trainer's fast=True, fallback=False, budgets 1/1/1) at every decision point of that side
(each request, wait included):
  client     on the tracker's public boards (Tracker.board: the side's view of the protocol + its requests), belief
             initialised from the team-preview species, as arena/policy/agent.py does live
  reference  on the engine's state of PS's omniscient snapshot at the same points (from_ps_snapshot, the
             PublicEvents ring of arena/tools/diff_obs.py reference_state: records with true refs, reveals folded by
             revealed.py), belief initialised from the apparent sheet species (Greninja-Bond reads Greninja), as train/envs.py RealEnv does
A third chain applies reveals only (the previous client) for the sharpness comparison. After each step the skeleton
posteriors and SP marginals are compared (max abs difference); the summary counts exactly equal steps, the steps
where only the hidden-information slots differ, and the per-turn sharpness (entropy / max skeleton probability /
SP std, over the opponent's revealed slots) of the three chains.

    MEM_CAP_GB=8 bash scripts/memguard.sh uv run python -m arena.tools.belief_parity /tmp/views.jsonl --max-battles 40
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

import numpy as np

from arena.policy import protocol as P
from arena.policy.tracker import Tracker

TOL = 1e-5


def _probs(b):
    lw = np.asarray(b.logw, np.float64)
    fin = np.isfinite(lw)
    m = np.where(fin.any(-1, keepdims=True), np.max(np.where(fin, lw, -np.inf), -1, keepdims=True), 0.0)
    w = np.where(fin, np.exp(lw - m), 0.0)
    z = w.sum(-1, keepdims=True)
    return np.where(z > 0, w / np.maximum(z, 1e-300), 0.0)


def compare(bc, br):
    """Per opponent sheet slot: max |p_client - p_ref| over skeletons and over SP marginals."""
    dp = np.abs(_probs(bc) - _probs(br)).max(-1)
    ds = np.abs(np.asarray(bc.sp, np.float64) - np.asarray(br.sp, np.float64)).max((-1, -2))
    return dp, ds


def run(path, max_battles=0, verbose=False, samples=5):
    import jax
    import jax.numpy as jnp
    from arena.policy import belief as AB
    from arena.tools import diff_obs as D
    from vgcjax.agent import belief as BL
    from vgcjax.agent import tracker as TR
    from vgcjax.battle import revealed as RV
    from vgcjax.env.obs import APPARENT_SPECIES as APPARENT
    from vgcjax.interop.team import team_from_sets
    eng = D.Engine(True)
    pri = AB.load_priors()
    step = jax.jit(AB.belief_step_fn(pri=pri, cfg=eng.cfg))
    init = jax.jit(lambda sp: BL.init(pri, sp))
    reveal = jax.jit(lambda b, st0, st1, o: TR._apply_reveals(b, pri, RV.revealed(st0), RV.revealed(st1), o))
    J = lambda t: jax.tree_util.tree_map(jnp.asarray, t)  # noqa: E731
    out = collections.Counter()
    worst = []
    sharp = collections.defaultdict(lambda: collections.defaultdict(list))   # chain -> turn -> values
    slot_diff = collections.Counter()
    for bi, line in enumerate(open(path)):
        if max_battles and bi >= max_battles:
            break
        b = json.loads(line)
        true_species = APPARENT[np.asarray(team_from_sets(b["team_sets"]).species)]   # train/envs.py: apparent
        for p, side in enumerate(("p1", "p2")):
            o = 1 - p
            trk = Tracker(side, b["teams"][p], closed_sheets=True)
            trk.keep_boards = True
            bc = br = bv = None
            prev_c = prev_r = None
            prev_n = 0
            for d in b["decisions"]:
                trk.feed_many(P.player_view(d["log"], side))
                req = d["requests"][p]
                if req is None:
                    continue
                trk.on_request(req)
                board, n = trk.boards.pop()
                ref = D.reference_state(eng, b, d, trk)
                ref.events.step_start[...] = prev_n
                prev_n = n
                board, ref = J(board), J(ref)
                if bc is None:
                    bc = bv = init(jnp.asarray(trk.team["species"][o], jnp.int32))
                    br = init(jnp.asarray(true_species[o], jnp.int32))
                else:
                    bc = step(bc, prev_c, board, jnp.asarray(p, jnp.int32))
                    br = step(br, prev_r, ref, jnp.asarray(p, jnp.int32))
                    bv = reveal(bv, prev_c, board, o)
                prev_c, prev_r = board, ref
                bcn, brn, bvn = jax.device_get((bc, br, bv))
                dp, ds = compare(bcn, brn)
                same_sp = trk.team["species"][o] == true_species[o]
                bad = (dp > TOL) | (ds > TOL)
                out["steps"] += 1
                out["exact"] += int(not bad.any())
                out["exact_on_same_species"] += int(not (bad & same_sp).any())
                for i in np.flatnonzero(bad):
                    slot_diff["species_differs" if not same_sp[i] else "same_species"] += 1
                if (bad & same_sp).any() and len(worst) < samples:
                    worst.append(dict(battle=bi, side=side, k=d["k"], turn=d["turn"], dp=dp.round(4).tolist(),
                                      ds=ds.round(4).tolist()))
                full_vs_rev = compare(bcn, bvn)
                out["likelihood_moved"] += int(((full_vs_rev[0] > TOL) | (full_vs_rev[1] > TOL)).any())
                out["overflow_client"] += int(bool(bcn.overflow))
                out["overflow_ref"] += int(bool(brn.overflow))
                seen = np.zeros(6, bool)
                for mon in trk.mons[o]:
                    if mon.switched_in > 0:
                        seen[mon.sheet] = True
                if seen.any() and not req.get("wait"):
                    t = min(int(d["turn"]), 20)
                    for name, bb in (("client", bcn), ("reference", brn), ("reveals_only", bvn)):
                        sh = AB.sharpness(bb)
                        for key in ("entropy", "pmax", "sp_std"):
                            v = sh[key][seen]
                            v = v[np.isfinite(v)]
                            if v.size:
                                sharp[name][(t, key)].append(float(v.mean()))
        if verbose:
            print(f"battle {bi}: {dict(out)}", flush=True)
    table = {}
    for name, d in sharp.items():
        table[name] = {f"t{t:02d}.{k}": round(float(np.mean(v)), 4) for (t, k), v in sorted(d.items())}
    return dict(summary=dict(out), slot_diffs=dict(slot_diff), samples=worst, sharpness=table)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("views")
    ap.add_argument("--max-battles", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.views, a.max_battles, a.verbose)
    s = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w").write(s)
    print(json.dumps({k: res[k] for k in ("summary", "slot_diffs", "samples")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
