"""Shape-only check of the REAL engine + the pilot policy rollout / train step via jax.eval_shape (no XLA compile; like
scripts/trace_check.py). Catches Obs / StepOut / mask shape or dtype mismatches between the engine and train/ before a GPU
run. Never jit the real env on a laptop (its step needs ~44 GB to compile on CPU).

    MEM_CAP_GB=6 bash scripts/memguard.sh uv run python train/check_real_shapes.py [--stage impl] [--num_envs 8]
"""
import argparse
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp

from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex
from train import envs as E, policy as P, ppo as PPO, teams as TM


def check_capture(tr, env, ts, a):
    """Replay capture (Trainer.evaluate_capture) on the real env's shapes: the per-step capture program, the device
    buffer bytes for capture_k envs x capture_steps steps, and the step's PublicEvents in the stats."""
    k = jax.random.PRNGKey(3)
    B = tr.B
    es_s, out_s = jax.eval_shape(tr._env_reset, k)
    acts = jax.ShapeDtypeStruct((B, 2), jnp.int32)
    _, out2_s, st_s = jax.eval_shape(lambda es, ac, kk: jax.vmap(env.step)(es, ac, jax.random.split(kk, B)), es_s, acts,
                                     k)
    assert st_s.ev_rec.shape == (B, 64, 8) and st_s.ev_n.shape == (B,), (st_s.ev_rec.shape, st_s.ev_n.shape)
    idx = jnp.arange(a.capture_k, dtype=jnp.int32) % B
    for opp_policy in (False, True):
        buf = jax.eval_shape(lambda p, o, ac: tr._cap_buffers(a.capture_steps, (p, p, opp_policy, idx, o,
                                                                                o.has_decision, ac)),
                             ts.params, out_s, acts)
        new = jax.eval_shape(lambda b, p, o, ac, o2, st: tr._cap_step_fn(b, jnp.asarray(0), opp_policy, p, p, idx, o,
                                                                         ac, o2, st), buf, ts.params, out_s, acts,
                             out2_s, st_s)
        same = jax.tree_util.tree_all(jax.tree_util.tree_map(lambda x, y: x.shape == y.shape and x.dtype == y.dtype,
                                                             buf, new))
        nbytes = sum(x.size * x.dtype.itemsize for x in jax.tree_util.tree_leaves(buf))
        per = {kk: sum(x.size * x.dtype.itemsize for x in jax.tree_util.tree_leaves(v)) // a.capture_steps
               for kk, v in buf["steps"].items()}
        print(f"capture (opp policy {opp_policy}): buffers {nbytes / 2 ** 20:.1f} MiB for {a.capture_k} envs x "
              f"{a.capture_steps} steps; carry shapes stable {same}; per step bytes "
              f"{dict(sorted(per.items(), key=lambda kv: -kv[1])[:6])}")
        assert same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="impl")
    ap.add_argument("--num_envs", type=int, default=8)
    ap.add_argument("--num_steps", type=int, default=2)
    ap.add_argument("--meta_teams", default="data/teams/real_sheets_mc_v1.jsonl")
    ap.add_argument("--gen_teams", default="data/teams/bank_core.npz")
    ap.add_argument("--bo1", type=int, default=1, help="closed sheets + belief (as train/pilot_ppo.py --bo1)")
    ap.add_argument("--priors", default="data/priors/set_priors_bo1.npz")
    ap.add_argument("--capture_k", type=int, default=10, help="replay capture slots (0 = skip the capture check)")
    ap.add_argument("--capture_steps", type=int, default=160, help="capture buffer steps (pilot: 4 x max_turns)")
    a = ap.parse_args()
    t0 = time.time()
    mix = TM.build_mix(a.stage, a.meta_teams, a.gen_teams)
    pri = None
    if a.bo1:
        from vgcjax.agent import belief as BL
        pri = BL.load_priors(a.priors)
    env = E.RealEnv(EngineConfig(stage=a.stage, max_turns=40, events=True, closed_sheets=bool(a.bo1)),
                    load_dex(a.stage), mix, pri=pri)
    model = P.Policy(use_belief=bool(a.bo1))
    cfg = PPO.PPOConfig(num_envs=a.num_envs, num_steps=a.num_steps, minibatch_size=8, num_opp_groups=2, hof_size=4)
    tr = PPO.Trainer(cfg, env, model)
    _, out = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
    print("real obs:", jax.tree_util.tree_map(lambda s: (s.shape, str(s.dtype)), out.obs))
    obs1 = jax.tree_util.tree_map(lambda s: jax.ShapeDtypeStruct(s.shape[1:], s.dtype), out.obs)
    ts = jax.eval_shape(lambda k, o: tr.init_state(k, o), jax.random.PRNGKey(0), obs1)
    print(f"policy params: {P.count_params(ts.params) / 1e6:.2f}M")
    carry = jax.eval_shape(tr._init_carry, jax.random.PRNGKey(1), ts)
    ts2, carry2, metrics = jax.eval_shape(tr._train_step, ts, carry)
    print("train_step metrics:", sorted(metrics))
    ev = jax.eval_shape(lambda p, q, k, o: tr._evaluate(p, q, k, o, a.num_envs, 2), ts.params, ts.params,
                        jax.random.PRNGKey(2), jnp.asarray(1))   # n_envs / n_steps static
    print("evaluate:", sorted(ev))
    if a.capture_k:
        check_capture(tr, env, ts, a)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30)
    print(f"check_real_shapes ok: {time.time() - t0:.1f}s, peak rss {rss:.1f} GB")


if __name__ == "__main__":
    main()
