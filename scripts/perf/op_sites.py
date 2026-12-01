"""Where a function's inlined copies come from: ops under each distinct caller line of the named functions.
    PYTHONPATH=. uv run python scripts/perf/op_sites.py switch_in_vec after_set_status synchronize post_action"""
import collections
import sys

import jax
import jax.numpy as jnp

from vgcjax.battle import step as STEP
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex
from vgcjax.env import teambank as TB
from vgcjax.env.autoreset import AutoResetEnv

names = sys.argv[1:]
dex = load_dex("impl")
cfg = EngineConfig(stage="impl", max_turns=40, events=True)
env = AutoResetEnv(cfg, dex, TB.load("data/teams/bank_core.npz"))
es, _ = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
jx = jax.make_jaxpr(lambda s: STEP.step(s, jnp.zeros(2, jnp.int32), jax.random.PRNGKey(1), cfg, dex))(es.state)
sites = {n: collections.Counter() for n in names}


def walk(j):
    for e in j.eqns:
        tb = e.source_info.traceback
        fr = [f for f in (tb.frames if tb else []) if "/vgcjax/" in f.file_name][::-1]      # outer -> inner
        for n in names:
            for i, f in enumerate(fr):
                if f.function_name == n:
                    caller = fr[i - 1] if i else None
                    key = f"{caller.file_name.split('vgcjax/')[1]}:{caller.function_name}:{caller.line_num}" \
                        if caller else "(loop body root)"
                    sites[n][key] += 1
                    break
        for p in e.params.values():
            for sub in (p if isinstance(p, (list, tuple)) else [p]):
                if hasattr(sub, "jaxpr"):
                    walk(sub.jaxpr if hasattr(sub.jaxpr, "eqns") else sub.jaxpr.jaxpr)
                elif hasattr(sub, "eqns"):
                    walk(sub)


walk(jx.jaxpr)
for n in names:
    c = sites[n]
    print(f"\n== {n}: {sum(c.values())} ops over {len(c)} caller lines")
    for k, v in c.most_common(25):
        print(f"  {v:8d}  {k}")
