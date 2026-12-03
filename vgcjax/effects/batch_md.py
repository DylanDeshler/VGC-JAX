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


# ------------------------------------------------------------------ Commander (Tatsugiri + Dondozo) / Order Up
CMD = _aid("commander") > 0 and "commanding" in ids.CONDITIONS and "commanded" in ids.CONDITIONS


def is_commanding(st, refs):
    """pokemon.volatiles['commanding'] for refs [...] (False when Commander is out of the id space)."""
    if not CMD:
        return jnp.zeros(jnp.shape(refs), bool)
    from vgcjax.effects import conditions as CO
    return CO.has_volatile(st, jnp.clip(jnp.asarray(refs, I32), 0, 7), CO.cid("commanding"))


def is_commanded(st, refs):
    """pokemon.volatiles['commanded'] for refs [...]."""
    if not CMD:
        return jnp.zeros(jnp.shape(refs), bool)
    from vgcjax.effects import conditions as CO
    return CO.has_volatile(st, jnp.clip(jnp.asarray(refs, I32), 0, 7), CO.cid("commanded"))


def commander_trapped(st, r):
    """commanded / commanding onTrapPokemon (priority -11): pokemon.trapped = true (data/conditions.ts:824-827,
    838-841)."""
    return is_commanding(st, r) | is_commanded(st, r)


def drag_out_blocked(st, refs):
    """commanded / commanding onDragOut (priority 2, before Guard Dog's 1): return false (data/conditions.ts:819-822,
    833-836)."""
    return is_commanding(st, refs) | is_commanded(st, refs)


if CMD:
    from vgcjax.effects.hooks import handler as _h
    _h(ids.HOOK_SWITCHIN, _aeff("commander"), prefix=ids.PFX_ANY,
       ps="data/abilities.ts:605-608 commander.onAnySwitchIn (abilities.switch_in_vec -> commander_update)")(
        lambda hc, st, dex, rng: (hc, st, rng))

_CMD_ORDER = (0, 2, 4, 1, 3, 5, 6)      # {atk, spa, spe, def, spd} key order of commanded.onStart's boost


def _sid(name):
    return getattr(ids, f"SPECIES_{name.upper()}", -1)


def _family(st, dex, r):
    """toID(pokemon.baseSpecies.baseSpecies)."""
    return dex.species_base_species[mget(st.mons.base_species, r).astype(I32)].astype(I32)


def commander_update(st, dex, rng, r, on):
    """Commander onUpdate (data/abilities.ts:612-639; onStart and onAnySwitchIn call it for the holder):
    a queued runSwitch at the head (queue.peek()) -> return; pokemon.switchFlag or the ally's -> return; no living ally
    (allies(): hp > 0), or not Tatsugiri + Dondozo (baseSpecies.baseSpecies) -> removeVolatile('commanding') (no End);
    not commanding: the ally already commanded -> return, else queue.cancelAction(pokemon), '-activate' pokemon
    'ability: Commander' '[of] ally' (the oracle drops [of]), addVolatile('commanding') (no handlers but the passive
    ones), ally.addVolatile('commanded', pokemon): onStart boost({atk: 2, spa: 2, spe: 2, def: 2, spd: 2}, ally)
    (data/conditions.ts:816-818; source = the holder, effect = commanded); commanding with a fainted ally: unreachable
    (allies() already drops it). Returns (st, rng)."""
    if not CMD:
        return st, rng
    from vgcjax.battle import events as EV
    from vgcjax.battle import move_pipeline as MP
    from vgcjax.battle import queue as Q
    from vgcjax.battle import state as S
    from vgcjax.effects import conditions as CO
    m = st.mons
    r = jnp.clip(jnp.asarray(r, I32), 0, 7)
    go = jnp.asarray(on) & (mget(m.ability, r) == _aid("commander")) & mget(m.is_active, r)
    _, hk, anyq = Q.head(st.queue)
    go = go & ~(anyq & (hk == S.Q_RUN_SWITCH))
    ally = MP.living_ally(st, r)
    a = jnp.clip(ally, 0, 7)
    go = go & (mget(m.switch_flag, r) == 0) & ~((ally >= 0) & (mget(m.switch_flag, a) != 0))
    pair = (ally >= 0) & (_family(st, dex, r) == _sid("tatsugiri")) & (_family(st, dex, a) == _sid("dondozo"))
    cmd = is_commanding(st, r)
    st, rng, _ = CO.remove_volatile(st, dex, rng, r, CO.cid("commanding"), go & ~pair & cmd)
    act = go & pair & ~cmd & ~is_commanded(st, a)
    st = Q.cancel_action(st, r, act)
    st = EV.emit(st, act, EV.EV_ACTIVATE, actor=r, move=_aeff("commander"))
    st = CO.add_plain_volatile(st, r, CO.cid("commanding"), act)
    # addVolatile('commanded', pokemon): no TryAddVolatile / duration / Restart applies; Start = the boost
    st = CO.add_plain_volatile(st, a, CO.cid("commanded"), act)
    d = jnp.asarray([2, 2, 2, 2, 2, 0, 0], I32)
    st, _ = MP.boost(st, a, d, act, order=_CMD_ORDER, primary=True, source=r, effect=CO.eff("commanded"))
    return st, rng


def order_up(st, dex, u, on):
    """Order Up onAfterMoveSecondarySelf ([C] data/mods/champions/moves.ts:708-725): the user commanded and its
    source Tatsugiri active (the commanding ally: the source can only leave by fainting and Species Clause keeps a
    second Tatsugiri out) -> boost by the Tatsugiri's baseSpecies.forme: Droopy {def: 1}, Stretchy {spe: 1}, else
    {atk: 1} (target = source = the user, effect = Order Up). Returns st."""
    if not CMD or getattr(ids, "MOVE_ORDERUP", -1) <= 0:
        return st
    from vgcjax.battle import move_pipeline as MP
    m = st.mons
    u = jnp.clip(jnp.asarray(u, I32), 0, 7)
    ally = MP.living_ally(st, u)
    a = jnp.clip(ally, 0, 7)
    go = jnp.asarray(on) & is_commanded(st, u) & (ally >= 0) & is_commanding(st, a) & \
        (_family(st, dex, a) == _sid("tatsugiri"))
    bs = mget(m.base_species, a).astype(I32)
    k = jnp.where(bs == _sid("tatsugiridroopy"), 1, jnp.where(bs == _sid("tatsugiristretchy"), 4, 0))
    d = jnp.zeros(7, I32).at[k].set(1)
    from vgcjax.battle import common as C
    st, _ = MP.boost(st, u, d, go, primary=True, source=u, effect=C.eff_move(ids.MOVE_ORDERUP))
    return st
