"""Belief features for the policy (Bo1 closed team sheets).

BeliefObs is what the policy sees of a player's belief about the opponent's six sheet slots (vgcjax/agent/belief.py):
the skeleton posterior p[6, K] together with each skeleton's ids (item / ability / nature / 4 moves), so the policy can
form belief-weighted embeddings with the same tables it uses for revealed ids, plus the per-stat SP posterior mean /
std and two flags (evidence outside the prior's support; an update was dropped).

BObs bundles one player's Obs with its BeliefObs. It is a pytree (vmap / scan / tree_map treat it like Obs) and
forwards the Obs fields (meta, masks_*, sheet, ...) so the trainer, bots and policy heads read it exactly like an Obs.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from vgcjax.agent import belief as BL
from vgcjax.env.obs import Obs

F32, I16 = jnp.float32, jnp.int16


@struct.dataclass
class BeliefObs:
    p: jax.Array         # f32[6, K] skeleton posterior (0 for ruled-out / padding skeletons)
    item: jax.Array      # i16[6, K]
    ability: jax.Array   # i16[6, K]
    nature: jax.Array    # i16[6, K]
    moves: jax.Array     # i16[6, K, 4]
    sp_mean: jax.Array   # f32[6, 6] posterior mean SP per stat / 32
    sp_std: jax.Array    # f32[6, 6] posterior std / 16
    flags: jax.Array     # f32[6, 3] off_prior, overflow, non-finite belief state (sanitised to 0)


def belief_obs(b: BL.Belief, pri: BL.Priors) -> BeliefObs:
    p = BL.skel_probs(b)
    sp = b.species
    v = jnp.arange(b.sp.shape[-1], dtype=F32)
    mean = jnp.sum(b.sp * v, axis=-1)
    std = jnp.sqrt(jnp.maximum(jnp.sum(b.sp * v ** 2, axis=-1) - mean ** 2, 0.0))
    bad = jnp.any(~jnp.isfinite(b.sp), axis=(1, 2)) | jnp.any(jnp.isnan(b.logw), axis=1)
    flags = jnp.stack([b.off_prior.astype(F32), jnp.broadcast_to(b.overflow.astype(F32), (6,)), bad.astype(F32)], -1)
    clean = lambda x: jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(F32)  # noqa: E731
    return BeliefObs(p=clean(jnp.where(jnp.isfinite(p), p, 0.0)), item=pri.skel_item[sp].astype(I16),
                     ability=pri.skel_ability[sp].astype(I16), nature=pri.skel_nature[sp].astype(I16),
                     moves=pri.skel_moves[sp].astype(I16), sp_mean=clean(mean / 32.0), sp_std=clean(std / 16.0),
                     flags=flags)


def prior_obs(pri: BL.Priors, species) -> BeliefObs:
    """BeliefObs of the untouched prior (start of a battle; the mock env, which never updates it)."""
    return belief_obs(BL.init(pri, species), pri)


@struct.dataclass
class BObs:
    obs: Obs
    bel: BeliefObs

    # Obs passthrough (read-only)
    meta = property(lambda s: s.obs.meta)
    field = property(lambda s: s.obs.field)
    side = property(lambda s: s.obs.side)
    sheet = property(lambda s: s.obs.sheet)
    own = property(lambda s: s.obs.own)
    mon = property(lambda s: s.obs.mon)
    events = property(lambda s: s.obs.events)
    masks_slot = property(lambda s: s.obs.masks_slot)
    masks_pair = property(lambda s: s.obs.masks_pair)
    masks_preview = property(lambda s: s.obs.masks_preview)


def unwrap(obs, belief=None):
    """(Obs, BeliefObs | None) from an Obs or a BObs."""
    if isinstance(obs, BObs):
        return obs.obs, obs.bel
    return obs, belief
