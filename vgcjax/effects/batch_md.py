"""Reg M-D additions (ADR-109; PS dd7a835): content the M-C banlist excluded. Items first:

- Choice Band / Choice Specs (data/items.ts): onModifyAtk / onModifySpA (priority 1) chainModify(1.5); the choicelock
  volatile (onModifyMove / onStart) is shared with Choice Scarf (effects/disables.py CHOICE_ITEMS).
- Assault Vest: onModifySpD (priority 1) chainModify(1.5); onDisableMove: every Status move but Me First.
- Flame Orb / Toxic Orb: onResidual (order 28, subOrder 3) pokemon.trySetStatus('brn' / 'tox', pokemon) (the status
  line: '[from] item: X', effects/statuses.py _start_msg).
- Weakness Policy: onDamagingHit: !move.damage && !move.damageCallback && typeMod > 0 -> target.useItem() (boosts
  atk +2, spa +2 while held: effects/items.py use_item).
"""
from __future__ import annotations

import jax.numpy as jnp

from vgcjax.battle.util import mget
from vgcjax.data import ids
from vgcjax.effects.hooks import handler
from vgcjax.effects.items import holds, iid, ieff, use_item
from vgcjax.effects.modifiers import mod

I32 = jnp.int32


# ------------------------------------------------------------------ Choice Band / Choice Specs
def _always(ctx, h):
    return jnp.ones(jnp.shape(h), bool), jnp.asarray(6144, I32), None


if iid("choiceband") > 0:
    mod("ModifyAtk", ieff("choiceband"), ps="data/items.ts choiceband.onModifyAtk")(_always)
if iid("choicespecs") > 0:
    mod("ModifySpA", ieff("choicespecs"), ps="data/items.ts choicespecs.onModifySpA")(_always)

# ------------------------------------------------------------------ Assault Vest
if iid("assaultvest") > 0:
    mod("ModifySpD", ieff("assaultvest"), ps="data/items.ts assaultvest.onModifySpD")(_always)


def assault_vest_disable(st, dex, r, dis, on):
    """assaultvest.onDisableMove: every Status move slot except Me First -> disableMove. `dis` i8[4] -> i8[4]."""
    if iid("assaultvest") <= 0:
        return dis
    mids = mget(st.mons.move_ids, jnp.clip(jnp.asarray(r, I32), 0, 7)).astype(I32)
    cat = dex.move_category[jnp.clip(mids, 0, len(ids.MOVES) - 1)]
    mefirst = getattr(ids, "MOVE_MEFIRST", -1)
    go = jnp.asarray(on) & holds(st, r, "assaultvest")
    return jnp.where(go & (mids > 0) & (cat == ids.CAT_STATUS) & (mids != mefirst), 1, dis)


# ------------------------------------------------------------------ Flame Orb / Toxic Orb
for _orb in ("flameorb", "toxicorb"):
    if iid(_orb) > 0:
        handler(ids.HOOK_RESIDUAL, ieff(_orb), ps=f"data/items.ts {_orb}.onResidual (items.residual)")(
            lambda hc, st, dex, rng: (hc, st, rng))


def orb_residual(st, dex, rng, r, on):
    """Flame Orb / Toxic Orb onResidual: pokemon.trySetStatus('brn' / 'tox', pokemon) (source = the holder,
    sourceEffect = the item). Returns (st, rng)."""
    from vgcjax.effects import statuses as STS
    for orb, status in (("flameorb", ids.COND_BRN), ("toxicorb", ids.COND_TOX)):
        if iid(orb) > 0:
            go = jnp.asarray(on) & holds(st, r, orb) & (mget(st.mons.hp, r) > 0)
            st, rng, _ = STS.try_set_status(st, dex, rng, r, status, go, source=r, source_effect=ieff(orb))
    return st, rng


# ------------------------------------------------------------------ Weakness Policy
WP_BOOSTS = jnp.asarray([2, 0, 2, 0, 0, 0, 0], I32)


def weakness_policy(st, t, damaged, formula, type_mod):
    """onDamagingHit(damage, target, source, move): a formula hit (no fixed damage / damageCallback) with typeMod > 0
    -> target.useItem() (alive and active: '-enditem', boost {atk: 2, spa: 2} source = the holder, item used)."""
    if iid("weaknesspolicy") <= 0:
        return st
    r = jnp.clip(jnp.asarray(t, I32), 0, 7)
    m = st.mons
    go = jnp.asarray(damaged) & formula & (type_mod > 0) & holds(st, r, "weaknesspolicy") & (mget(m.hp, r) > 0) & \
        mget(m.is_active, r)
    return use_item(st, r, go, boosts=WP_BOOSTS, boost_source=r)
