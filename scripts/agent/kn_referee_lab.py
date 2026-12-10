"""Lab measurements for the knowledge referee (train/kn_referee.py) on real RealEnv rollout states.

  (a) referee metrics (formula / belief / total error) on states of a 2048-env Bo1 rollout with uniform legal actions
  (b) cost of a hybrid feature: engine-exact damage of the observer's active moves into the foe actives (16 calcs per
      observer; the same calc on the foe's top-1 belief set costs the same), for B envs x 2 observers, plus the
      in-direction too (32 per observer), compile and per-call time

    PYTHONPATH=. python scripts/agent/kn_referee_lab.py --num_envs 2048 --steps 48 --every 8 --sample 512
"""
from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_envs", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--sample", type=int, default=512)
    ap.add_argument("--priors", default="data/priors/set_priors_bo1.npz")
    ap.add_argument("--meta_teams", default="data/teams/real_sheets_md_v1.jsonl")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from train import envs as E, kn_referee as R, teams as TM
    from vgcjax.agent import belief as BL
    from vgcjax.config import EngineConfig
    from vgcjax.core.dex import load_dex
    from vgcjax.env import api
    from vgcjax.battle import state as S
    stage = "impl"
    mix = TM.build_mix(stage, a.meta_teams, "data/teams/bank_core.npz", usage_alpha=0.5)
    pri = BL.load_priors(a.priors)
    cfg = EngineConfig(stage=stage, max_turns=40, events=True, closed_sheets=True)
    dex = load_dex(stage)
    env = E.RealEnv(cfg, dex, mix, pri=pri)
    B = a.num_envs
    t0 = time.time()
    es, out = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), B))
    acts = jax.jit(jax.vmap(lambda k, mk, ph: api.random_actions(k, mk, ph)))
    step = jax.jit(lambda es, ac, ks: env.batch_step(es, ac, ks))
    masks = jax.jit(jax.vmap(lambda st: api.legal_masks(st, cfg, dex)))
    ref = jax.jit(lambda s, o, b, p: R.referee_raw(s, o, b, p, cfg, dex))
    raws, t_ref = [], []
    for t in range(a.steps):
        k = jax.random.PRNGKey(1000 + t)
        st = es.env.state
        ac = acts(jax.random.split(k, B), masks(st), st.meta.phase)
        es, out, _ = step(es, ac, jax.random.split(jax.random.fold_in(k, 1), B))
        if t == 0:
            jax.block_until_ready(out.reward)
            print(f"env compile + first step {time.time() - t0:.0f}s", flush=True)
        if t % a.every == a.every - 1:
            st = es.env.state
            mv = np.flatnonzero(np.asarray(st.meta.phase) == S.MOVE)[: a.sample]
            take = lambda x: x[mv]                                            # noqa: E731
            sb = jax.tree_util.tree_map(take, st)
            for p in (0, 1):
                o = jax.tree_util.tree_map(lambda x: take(x)[:, p], out.obs.obs)
                b = jax.tree_util.tree_map(lambda x: take(x)[:, p], out.obs.bel)
                tt = time.time()
                raws.append(jax.device_get(ref(sb, o, b, jnp.asarray(p, jnp.int32))))
                t_ref.append(time.time() - tt)
            print(f"step {t}: referee on {len(mv)} move-phase states x 2 ({t_ref[-2]:.1f}s, {t_ref[-1]:.1f}s)",
                  flush=True)
    raw = {k: np.concatenate([r[k] for r in raws]) for k in raws[0]}
    res = R.summarize(raw)
    print(json.dumps(res, indent=1), flush=True)

    # (b) hybrid cost: engine calcs for every env and both observers on the current states
    st = es.env.state

    timings = {}
    for name, f in (("both_dirs_32", lambda s, p: R.engine_calcs(s, p, cfg, dex)),):
        g = jax.jit(jax.vmap(lambda s: jax.vmap(lambda p: f(s, p))(jnp.arange(2))))
        tc = time.time()
        comp = g.lower(st).compile()
        ct = time.time() - tc
        jax.block_until_ready(comp(st))
        ts = []
        for _ in range(5):
            tt = time.time()
            jax.block_until_ready(comp(st))
            ts.append(time.time() - tt)
        timings[name] = dict(compile_s=ct, ms_per_call=1e3 * float(np.median(ts)), envs=B)
        print(name, timings[name], flush=True)
    # out-direction only (16 calcs per observer): what an exact own-move feature needs
    from vgcjax.agent import fastcalc as FC
    g = jax.jit(jax.vmap(lambda s: jax.vmap(lambda p: _out16(s, p, cfg, dex, FC))(jnp.arange(2))))
    tc = time.time()
    comp = g.lower(st).compile()
    ct = time.time() - tc
    jax.block_until_ready(comp(st))
    ts = []
    for _ in range(5):
        tt = time.time()
        jax.block_until_ready(comp(st))
        ts.append(time.time() - tt)
    timings["out_16"] = dict(compile_s=ct, ms_per_call=1e3 * float(np.median(ts)), envs=B)
    print("out_16", timings["out_16"], flush=True)
    if a.out:
        json.dump(dict(referee=res, timings=timings, n_states=int(raw["out_valid"].shape[0])), open(a.out, "w"),
                  indent=1)


def _out16(st, p, cfg, dex, FC):
    """16 engine calcs: observer p's active slot i move j into foe slot k (mean roll)."""
    p = jnp.asarray(p, jnp.int32)
    o = 1 - p
    act = st.sides.active.astype(jnp.int32)

    def one(i, j, k):
        b, bt = jnp.clip(act[p, i], 0, 3), jnp.clip(act[o, k], 0, 3)
        mv = st.mons.move_ids[p, b, j].astype(jnp.int32)
        dmg, _ = FC.damage_rolls(st, dex, cfg, mv, False, p * 4 + b, o * 4 + bt, False)
        return dmg.mean()
    I, J, K = np.meshgrid(np.arange(2), np.arange(4), np.arange(2), indexing="ij")
    return jax.vmap(one)(jnp.asarray(I.reshape(-1)), jnp.asarray(J.reshape(-1)), jnp.asarray(K.reshape(-1)))


if __name__ == "__main__":
    main()
