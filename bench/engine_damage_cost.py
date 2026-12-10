"""Cost of exact engine damage calcs (fastcalc.parts: the engine's damage event chain + formula) vs the policy's
approximate knowledge features (train/knowledge.py), batched on the accelerator.

States: PS snapshots of the arena fixture battles (arena/tools/gen_views.js --snap 1 output), at move decisions.
Per state the knowledge features need 48 calcs: own actives x 4 moves x 2 foes (16) and foe actives x 4 moves x 4 own
mons (32, one opponent set: the true one here). The bench times vmap over states x 48 calcs of parts() + rolls().

    uv run python -m bench.engine_damage_cost fixture --n 2048     (or a gen_views.js --snap 1 file)
"""
from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np


if __name__ == "__main__":
    import sys
    from vgcjax.agent import fastcalc as FC
    from vgcjax.battle.snapshot import from_ps_snapshot
    from vgcjax.config import EngineConfig
    from vgcjax.core.dex import load_dex
    from vgcjax.data import ids
    from train import knowledge as KN
    from vgcjax.env import api

    ap = argparse.ArgumentParser()
    ap.add_argument("views")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    cfg = EngineConfig(stage="impl", max_turns=40, closed_sheets=True, events=True)
    dex = load_dex("impl")
    states = []
    if a.views == "fixture":                       # the committed arena fixture: client-tracker states (no node/PS)
        sys.path.insert(0, "tests/unit")
        import test_arena_policy as TA

        def grab(trk, d, new, what):
            if what == "decide" and d["phase"] == "move":
                states.append(jax.tree_util.tree_map(np.asarray, trk.state()))
        for b in TA.BATTLES:
            for p in range(2):
                TA._replay(b, p, grab)
    else:
        for ln in open(a.views):
            b = json.loads(ln)
            for d in b["decisions"]:
                if d["phase"] == "move" and d.get("snap"):
                    states.append(jax.tree_util.tree_map(np.asarray, from_ps_snapshot(d["snap"], b["team_sets"])))
    print(f"{len(states)} move-decision states", flush=True)
    idx = np.arange(a.n) % len(states)
    batch = jax.tree_util.tree_map(lambda *x: np.stack(x), *[states[i] for i in idx])

    def triples(st):
        """48 (u, t, move) per state: own side 0 actives' moves into side-1 actives, side-1 actives into side-0's 4."""
        out = []
        for s, o in ((0, 1), (1, 0)):
            us = [st.sides.active[s, k].astype(jnp.int32) for k in range(2)]
            ts = [st.sides.active[o, k].astype(jnp.int32) for k in range(2)] if s == 0 else \
                [jnp.asarray(b, jnp.int32) for b in range(4)]
            for u in us:
                sh = st.sides.brought_sheet_idx[s, jnp.clip(u, 0, 3)].astype(jnp.int32)
                for j in range(4):
                    mv = st.team.moves[s, jnp.clip(sh, 0, 5), j].astype(jnp.int32)
                    for t in ts:
                        out.append(jnp.stack([s * 4 + jnp.clip(u, 0, 3), o * 4 + jnp.clip(t, 0, 3), mv]))
        return jnp.stack(out)                                                   # [48, 3]

    def one_state(st):
        tr = triples(st)

        def calc(x):
            P = FC.parts(st, dex, cfg, x[2], False, u=x[0], t=x[1])
            return FC.rolls(dex, cfg, x[2], P)[0][-1]
        return jax.vmap(calc)(tr)
    f = jax.jit(jax.vmap(one_state))
    t0 = time.time()
    lowered = f.lower(batch)
    t1 = time.time()
    comp = lowered.compile()
    t2 = time.time()
    print(f"engine calcs: lower {t1 - t0:.1f}s compile {t2 - t1:.1f}s", flush=True)
    jax.block_until_ready(comp(batch))
    ts = []
    for _ in range(a.reps):
        t = time.time()
        jax.block_until_ready(comp(batch))
        ts.append(time.time() - t)
    dt = float(np.median(ts))
    print(f"engine: {a.n} states x 48 calcs = {a.n * 48} calcs in {dt * 1e3:.1f} ms "
          f"({dt / (a.n * 48) * 1e9:.0f} ns/calc); per env step for {a.n} envs x 2 players: {2 * dt * 1e3:.1f} ms",
          flush=True)

    # knowledge features on the same states' observations (both players)
    obs = jax.jit(jax.vmap(lambda st: api.observe(st, 0, cfg, dex)))(batch)
    g = jax.jit(jax.vmap(lambda o: KN.knowledge(o)))
    t = time.time()
    jax.block_until_ready(g(obs))
    print(f"knowledge: compile + first {time.time() - t:.1f}s", flush=True)
    ts = []
    for _ in range(a.reps):
        t = time.time()
        jax.block_until_ready(g(obs))
        ts.append(time.time() - t)
    dk = float(np.median(ts))
    print(f"knowledge: {a.n} obs in {dk * 1e3:.2f} ms; per env step x 2 players: {2 * dk * 1e3:.2f} ms")
