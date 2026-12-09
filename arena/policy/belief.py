"""The training belief step for the policy client: vgcjax/agent/tracker.py belief_step, exactly as the trainer runs
it (train/envs.py RealEnv._update_beliefs: fast=True, fallback=False, the run's n_taken / n_dealt / n_speed budgets),
jitted at batch 1 on CPU. The client feeds it the public board states its tracker rebuilds (arena/policy/tracker.py
Tracker.belief_state) at consecutive decisions and the PublicEvents recorded in between.

Compiles move_pipeline.damage_parts (fastcalc's event chain), the action-speed sort key and the belief maths; never
the engine step (arena/tools/probe_belief_compile.py measures it).
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRIORS = "data/priors/set_priors_bo1.npz"


def load_priors(path=None):
    from vgcjax.agent import belief as BL
    path = path or PRIORS
    return BL.load_priors(path if os.path.isabs(path) else os.path.join(ROOT, path))


def engine_cfg(stage="impl", max_turns=40):
    from vgcjax.config import EngineConfig
    return EngineConfig(stage=stage, max_turns=max_turns, closed_sheets=True, events=True)


def belief_step_fn(n_taken=1, n_dealt=1, n_speed=1, fallback=False, pri=None, cfg=None, abstract=False):
    """f(b, st0, st1, player) -> Belief (unjitted): belief_step with events = EV.new_this_step(st1), as
    train/envs.py RealEnv._update_beliefs calls it. With abstract=True also example abstract args for lowering."""
    import jax
    import jax.numpy as jnp
    from vgcjax.agent import belief as BL
    from vgcjax.agent import tracker as TR
    from vgcjax.battle import events as EV
    from vgcjax.core.dex import load_dex
    pri = pri if pri is not None else load_priors()
    cfg = cfg if cfg is not None else engine_cfg()
    dex = load_dex(cfg.stage)

    def f(b, st0, st1, player):
        return TR.belief_step(b, pri, st0, st1, EV.new_this_step(st1), player, cfg, dex, n_taken=n_taken,
                              n_dealt=n_dealt, n_speed=n_speed, fast=True, fallback=fallback)
    if not abstract:
        return f
    from vgcjax.battle import state as S
    team = S.Team(species=jnp.zeros((2, 6), jnp.int16), item=jnp.zeros((2, 6), jnp.int16),
                  ability=jnp.zeros((2, 6), jnp.int16), nature=jnp.zeros((2, 6), jnp.int8),
                  gender=jnp.zeros((2, 6), jnp.int8), moves=jnp.zeros((2, 6, 4), jnp.int16),
                  sp=jnp.zeros((2, 6, 6), jnp.int8))
    st = jax.eval_shape(lambda: S.empty_state(team))
    b = jax.eval_shape(lambda: BL.init(pri, jnp.zeros(6, jnp.int32)))
    return f, (b, st, st, jax.ShapeDtypeStruct((), jnp.int32))


def sharpness(b, species=None):
    """Belief summary per opponent sheet slot (numpy): skeleton entropy (nats), max skeleton probability, mean SP
    std; slots without prior skeletons are NaN."""
    import numpy as np
    lw = np.asarray(b.logw, np.float64)
    fin = np.isfinite(lw)
    m = np.where(fin.any(-1, keepdims=True), np.max(np.where(fin, lw, -np.inf), -1, keepdims=True), 0.0)
    w = np.where(fin, np.exp(lw - m), 0.0)
    z = w.sum(-1, keepdims=True)
    p = np.where(z > 0, w / np.maximum(z, 1e-300), np.nan)
    ent = -np.nansum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0), -1)
    ent = np.where(fin.any(-1), ent, np.nan)
    sp = np.asarray(b.sp, np.float64)
    v = np.arange(sp.shape[-1])
    mean = (sp * v).sum(-1)
    std = np.sqrt(np.maximum((sp * v ** 2).sum(-1) - mean ** 2, 0.0)).mean(-1)
    return dict(entropy=ent, pmax=np.where(fin.any(-1), np.max(np.nan_to_num(p), -1), np.nan), sp_std=std)
