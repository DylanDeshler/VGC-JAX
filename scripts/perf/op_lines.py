"""Inclusive ops per line inside the named function (which statements / loops of it are heavy).
    PYTHONPATH=. uv run python scripts/perf/op_lines.py spread_move_hit [--top 30]"""
import collections
import sys

import jax
import jax.numpy as jnp

from vgcjax.battle import step as STEP
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex
from vgcjax.env import teambank as TB
from vgcjax.env.autoreset import AutoResetEnv

name = sys.argv[1]
top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 30
dex = load_dex("impl")
cfg = EngineConfig(stage="impl", max_turns=40, events=True)
env = AutoResetEnv(cfg, dex, TB.load("data/teams/bank_core.npz"))
es, _ = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
jx = jax.make_jaxpr(lambda s: STEP.step(s, jnp.zeros(2, jnp.int32), jax.random.PRNGKey(1), cfg, dex))(es.state)
lines = collections.Counter()


def walk(j):
    for e in j.eqns:
        tb = e.source_info.traceback
        fr = [f for f in (tb.frames if tb else []) if "/vgcjax/" in f.file_name][::-1]
        for i, f in enumerate(fr):
            if f.function_name == name:
                callee = fr[i + 1].function_name if i + 1 < len(fr) else "(own)"
                lines[(f.line_num, callee)] += 1
                break
        for p in e.params.values():
            for sub in (p if isinstance(p, (list, tuple)) else [p]):
                if hasattr(sub, "jaxpr"):
                    walk(sub.jaxpr if hasattr(sub.jaxpr, "eqns") else sub.jaxpr.jaxpr)
                elif hasattr(sub, "eqns"):
                    walk(sub)


walk(jx.jaxpr)
print(f"== {name}: {sum(lines.values())} ops")
for (ln, callee), v in lines.most_common(top):
    print(f"  {v:8d}  line {ln:5d}  -> {callee}")
