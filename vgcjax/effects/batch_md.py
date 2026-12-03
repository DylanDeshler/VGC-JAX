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


# ------------------------------------------------------------------ Toxic Boost / Transistor / Dragon's Maw
def _aid(name):
    return ids.ABILITIES.index(name) if name in ids.ABILITIES else -1


def _aeff(name):
    return ids.ABILITY_BASE + _aid(name) - 1


if _aid("toxicboost") > 0:
    @mod("BasePower", _aeff("toxicboost"), ps="data/mods/champions/abilities.ts toxicboost.onBasePower")
    def toxic_boost(ctx, h):
        """onBasePower (priority 19), the attacker's: psn / tox and a Physical move -> chainModify(2) (Champions)."""
        stt = mget(ctx.st.mons.status, jnp.clip(h, 0, 7)).astype(I32)
        phys = ctx.dex.move_category[ctx.move] == ids.CAT_PHYSICAL
        return ((stt == ids.COND_PSN) | (stt == ids.COND_TOX)) & jnp.broadcast_to(phys, jnp.shape(h)), \
            jnp.asarray(8192, I32), None

for _name, _ty, _m in (("transistor", "TYPE_ELECTRIC", 5325), ("dragonsmaw", "TYPE_DRAGON", 6144)):
    if _aid(_name) > 0:
        def _typed(ctx, h, _ty=_ty, _m=_m):
            """onModifyAtk / onModifySpA (priority 5): move.type === X -> chainModify."""
            return jnp.broadcast_to(ctx.mtype == getattr(ids, _ty), jnp.shape(h)), jnp.asarray(_m, I32), None
        mod("ModifyAtk", _aeff(_name), ps=f"data/abilities.ts {_name}.onModifyAtk")(_typed)
        mod("ModifySpA", _aeff(_name), ps=f"data/abilities.ts {_name}.onModifySpA")(_typed)


# ------------------------------------------------------------------ Special Order / Download (onStart)
def start_boosts(st, r, ab, on):
    """Special Order onStart: boost({spa: 1}). Download onStart: the foes' boosted, unmodified Def and SpD totals
    (getStat(stat, false, true)) -> Def total >= SpD total (and > 0): +1 SpA, else (SpD total > 0) +1 Atk. Both are
    the holder's own non-secondary ability boosts ('-ability' X Name 'boost' before the first change)."""
    from vgcjax.battle import move_pipeline as MP
    from vgcjax.core import stats as ST
    so = jnp.asarray(on) & (ab == _aid("specialorder")) if _aid("specialorder") > 0 else jnp.zeros((), bool)
    dl = jnp.asarray(on) & (ab == _aid("download")) if _aid("download") > 0 else jnp.zeros((), bool)
    if _aid("specialorder") <= 0 and _aid("download") <= 0:
        return st
    m = st.mons
    r = jnp.clip(jnp.asarray(r, I32), 0, 7)
    fs = 1 - r // 4
    act = st.sides.active[fs].astype(I32)
    frefs = fs * 4 + jnp.maximum(act, 0)
    live = (act >= 0) & ~mget(m.fainted, frefs) & mget(m.is_active, frefs)
    stats, boosts = mget(m.stats, frefs).astype(I32), mget(m.boosts, frefs).astype(I32)
    tdef = jnp.sum(jnp.where(live, ST.boosted(stats[:, 1], boosts[:, 1]), 0))
    tspd = jnp.sum(jnp.where(live, ST.boosted(stats[:, 3], boosts[:, 3]), 0))
    dl_spa = dl & (tdef > 0) & (tdef >= tspd)
    dl_atk = dl & ~dl_spa & (tspd > 0)
    d = jnp.zeros(7, I32).at[2].set((so | dl_spa).astype(I32)).at[0].set(dl_atk.astype(I32))
    go = so | dl_spa | dl_atk
    eff = jnp.where(so, _aeff("specialorder"), _aeff("download"))
    st, _ = MP.boost(st, r, d, go, primary=True, source=r, effect=eff, ab_msg=eff, simple=True)
    return st
