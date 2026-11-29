"""Scripted baseline players on one player's Obs (vmap outside). Both return an env action i32 (preview index or
slot0 * 29 + slot1), always legal under the obs masks.

  random     uniform over the legal joint actions (vgcjax.env.api.random_actions on the obs masks); random preview
  heuristic  per slot, the legal move with the highest base power (dex move_bp; ties random) at a random legal foe
             target (never the ally, no Mega); slot B respects pair_ok given slot A. A slot with no legal attacking
             move (forced switch, status-only moveset) picks uniformly among its legal options. Random preview.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from vgcjax.env import actions as A
from train.policy import slot_a_mask

NA = A.NA


def _uniform(key, mask):
    mask = jnp.where(jnp.any(mask), mask, True)
    return jax.random.categorical(key, jnp.where(mask, 0.0, -jnp.inf))


def random_bot(key, obs):
    k1, k2 = jax.random.split(key)
    jm = (obs.masks_slot[0][:, None] & obs.masks_slot[1][None, :] & obs.masks_pair).reshape(NA * NA)
    j = _uniform(k1, jm)
    p = _uniform(k2, obs.masks_preview)
    return jnp.where(obs.meta[0] == 0, p, j).astype(jnp.int32)


def heuristic_bot(key, obs, move_bp):
    """move_bp: f32[n_moves] base powers (env.move_bp)."""
    kp, ka, kb, kn = jax.random.split(key, 4)
    mon = obs.mon[0]
    pos = mon[:, 2].astype(jnp.int32)
    a_idx = jnp.arange(24)
    foe_t = ((a_idx % 6) // 2 < 2) & (a_idx % 2 == 0)

    def slot_pick(k, slot, mask):
        sel = ((pos == slot) & (mon[:, 0] > 0)).astype(jnp.int32)
        sheet_i = jnp.clip(jnp.sum(sel * mon[:, 1].astype(jnp.int32)), 0, 5)
        mids = obs.sheet[0, sheet_i, 5:9].astype(jnp.int32)
        bp = move_bp[mids][a_idx // 6]                                       # [24]
        ok = mask[:24] & foe_t & (bp > 0)
        score = jnp.where(ok, bp + jax.random.uniform(k, (24,)), -jnp.inf)   # ties (and the two targets) random
        best = jnp.argmax(score)
        return jnp.where(jnp.any(ok), best, _uniform(jax.random.fold_in(k, 1), mask))

    ma = slot_a_mask(obs)
    a = slot_pick(ka, 0, jnp.where(jnp.any(ma), ma, True))
    mb = obs.masks_slot[1] & obs.masks_pair[a]
    b = slot_pick(kb, 1, jnp.where(jnp.any(mb), mb, True))
    p = _uniform(kp, obs.masks_preview)
    return jnp.where(obs.meta[0] == 0, p, a * NA + b).astype(jnp.int32)
