"""Total traced ops of the engine step (STEP.step; no compile, ~1-2 min, ~2 GB) and of the heaviest helpers.
    PYTHONPATH=. uv run python scripts/perf/op_total.py"""
import collections
import jax
import jax.numpy as jnp
from scripts.op_count import walk
from vgcjax.battle import step as STEP
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex
from vgcjax.env import teambank as TB
from vgcjax.env.autoreset import AutoResetEnv

dex = load_dex("impl")
cfg = EngineConfig(stage="impl", max_turns=40, events=True)
env = AutoResetEnv(cfg, dex, TB.load("data/teams/bank_core.npz"))
es, _ = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
c = collections.Counter()
walk(jax.make_jaxpr(lambda s: STEP.step(s, jnp.zeros(2, jnp.int32), jax.random.PRNGKey(1), cfg, dex))(es.state).jaxpr, c)
print(f"STEP.step ops {sum(c.values())}  top primitives {c.most_common(8)}")
