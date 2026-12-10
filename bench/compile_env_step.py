"""Compile time of the training env step alone (RealEnv as train/pilot_ppo.py builds it, vmapped over --batch),
for comparing XLA_FLAGS / engine changes. Lowers and compiles ahead of time (no execution), persistent cache off.

    JAX_ENABLE_COMPILATION_CACHE=false XLA_PYTHON_CLIENT_PREALLOCATE=false \
      XLA_FLAGS="--xla_gpu_autotune_level=0" uv run python bench/compile_env_step.py --batch 2048
"""
import argparse
import os
import resource
import time

import jax
import jax.numpy as jnp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--bo1", type=int, default=1)
    ap.add_argument("--events", type=int, default=1)
    ap.add_argument("--meta_teams", default="data/teams/real_sheets_md_v1.jsonl")
    ap.add_argument("--gen_teams", default="data/teams/bank_core.npz")
    ap.add_argument("--priors", default="data/priors/set_priors_bo1.npz")
    ap.add_argument("--lower_only", action="store_true", help="stop after lowering (smoke test without a compile)")
    a = ap.parse_args()
    jax.config.update("jax_enable_compilation_cache", False)
    from train import envs as E, teams as TM
    from vgcjax.config import EngineConfig
    from vgcjax.core.dex import load_dex
    pri = None
    if a.bo1:
        from vgcjax.agent import belief as BL
        pri = BL.load_priors(a.priors)
    cfg = EngineConfig(stage="impl", max_turns=40, events=bool(a.events or a.bo1), closed_sheets=bool(a.bo1),
                       micro_steps=2)
    env = E.RealEnv(cfg, load_dex("impl"), TM.build_mix("impl", a.meta_teams, a.gen_teams), pri=pri)
    B = a.batch
    es, _ = jax.eval_shape(jax.vmap(env.reset), jax.ShapeDtypeStruct((B, 2), jnp.uint32))
    acts = jax.ShapeDtypeStruct((B, 2), jnp.int32)
    key = jax.ShapeDtypeStruct((2,), jnp.uint32)
    f = jax.jit(lambda s, x, k: jax.vmap(env.step)(s, x, jax.random.split(k, B)))
    print(f"devices {jax.devices()}  XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r}  batch {B}", flush=True)
    t0 = time.time()
    low = f.lower(es, acts, key)
    t1 = time.time()
    print(f"lower {t1 - t0:.1f}s", flush=True)
    if a.lower_only:
        return
    low.compile()
    t2 = time.time()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)   # KB on Linux
    print(f"compile {t2 - t1:.1f}s  (lower + compile {t2 - t0:.1f}s, peak rss {rss:.1f} GB)", flush=True)


if __name__ == "__main__":
    main()
