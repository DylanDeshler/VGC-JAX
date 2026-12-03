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


# ------------------------------------------------------------------ Adrenaline Orb
AO_BOOSTS = jnp.asarray([0, 0, 0, 0, 1, 0, 0], I32)


def intimidate_atk_capped(st, t):
    """Intimidate's boost.atk after ChangeBoost (Contrary, Simple) and getCappedBoost, before the boost (0 at the cap):
    Adrenaline Orb's `boost.atk === 0` test (a TryBoost deletion leaves it undefined: not 0)."""
    from vgcjax.effects import batch7c as B7C
    r = jnp.clip(jnp.asarray(t, I32), 0, 7)
    cur = mget(st.mons.boosts, r).astype(I32)
    d = jnp.zeros(7, I32).at[0].set(-1)
    d = jnp.where(mget(st.mons.ability, r) == _aid("contrary"), -d, d) if _aid("contrary") > 0 else d
    d = B7C.simple_double(st, r, d)
    return jnp.clip(cur[0] + d[0], -6, 6) - cur[0]


def adrenaline_orb(st, t, atk_capped, on):
    """Adrenaline Orb onAfterBoost(boost, target, source, effect) (data/items.ts adrenalineorb; after Rattled, an
    ability): effect Intimidate, target.boosts.spe !== 6 and boost.atk !== 0 -> target.useItem() ('-enditem', then
    boost {spe: 1} while held, '[from] item: Adrenaline Orb'). `on`: Intimidate's boost ran past its early returns
    (hp, active, foePokemonLeft)."""
    if iid("adrenalineorb") <= 0:
        return st
    r = jnp.clip(jnp.asarray(t, I32), 0, 7)
    m = st.mons
    go = jnp.asarray(on) & holds(st, r, "adrenalineorb") & (mget(m.hp, r) > 0) & mget(m.is_active, r) & \
        (st.sides.pokemon_left[1 - r // 4] > 0) & (mget(m.boosts, r)[4] != 6) & (atk_capped != 0)
    return use_item(st, r, go, boosts=AO_BOOSTS, boost_source=r)


# ------------------------------------------------------------------ Costar
def costar(st, r, on):
    """Costar onStart (data/abilities.ts costar; onSwitchInPriority -2): ally = pokemon.allies()[0] (hp > 0), none ->
    return; pokemon.boosts[i] = ally.boosts[i] for every stat; the crit volatiles are removed then re-added from the
    ally as for Psych Up (effects/batch_copy.py copy_crit_volatiles: their onStart prints '[silent]' for Costar);
    '-copyboost' pokemon ally '[from] ability: Costar'. Returns st."""
    if _aid("costar") <= 0:
        return st
    from vgcjax.battle import events as EV
    from vgcjax.battle import move_pipeline as MP
    from vgcjax.battle.util import mset
    from vgcjax.effects import batch_copy as BC
    m = st.mons
    r = jnp.clip(jnp.asarray(r, I32), 0, 7)
    ally = MP.living_ally(st, r)
    a = jnp.clip(ally, 0, 7)
    go = jnp.asarray(on) & (mget(m.ability, r) == _aid("costar")) & (ally >= 0)
    st = st.replace(mons=m.replace(boosts=mset(m.boosts, r, mget(m.boosts, a), go)))
    st = BC.copy_crit_volatiles(st, r, a, go)
    return EV.emit(st, go, EV.EV_COPYBOOST, actor=r, target=a, move=_aeff("costar"))


# ------------------------------------------------------------------ Color Change
def color_change(st, dex, t, u, move, on):
    """Color Change onAfterMoveSecondary(target, source, move) (data/abilities.ts colorchange; priority 0, Ability:
    with Pickpocket in effects/batch7b.py after_move_secondary): target.hp, target active, a non-Status move whose
    type (the active move's, after ModifyType) is not '???' and not one of target's types -> setType(type) (addedType
    cleared), '-start' target 'typechange' Type '[from] ability: Color Change' (START v2 = 1, as Protean). The
    position-1 Curse glitch (a queued Curse's targetLoc = -1) is not modelled. Returns st."""
    if _aid("colorchange") <= 0:
        return st
    from vgcjax.battle import events as EV
    from vgcjax.battle.util import mset
    r = jnp.clip(jnp.asarray(t, I32), 0, 7)
    m = st.mons
    mt = jnp.asarray(st.exec.mtype, I32)
    ty = mget(m.types, r).astype(I32)
    added = mget(m.added_type, r).astype(I32)
    has = (ty[0] == mt) | (ty[1] == mt) | (added == mt)
    go = jnp.asarray(on) & (mget(m.ability, r) == _aid("colorchange")) & (mget(m.hp, r) > 0) & \
        mget(m.is_active, r) & (dex.move_category[move] != ids.CAT_STATUS) & (mt != ids.TYPE_TYPELESS) & \
        (mt >= 0) & ~has                                  # no Terastallization in Champions: setType succeeds
    new = jnp.stack([mt, jnp.int32(-1)]).astype(m.types.dtype)
    m = m.replace(types=mset(m.types, r, new, go), added_type=mset(m.added_type, r, 0, go))
    e = _aeff("colorchange")
    return EV.emit(st.replace(mons=m), go, EV.EV_START, actor=r, move=e, v1=e, v2=1, flags=EV.F_FROM_ABILITY)


# ------------------------------------------------------------------ Slow Start
SS = _aid("slowstart") > 0
if SS:
    from vgcjax.effects import abilities as _AB
    _AB.fields("slowstart", ("counter", "int"))
    from vgcjax.effects.hooks import handler as _h2
    _h2(ids.HOOK_RESIDUAL, _aeff("slowstart"),
        ps="data/abilities.ts slowstart.onResidual (ability_reactions.residual -> slow_start_residual)")(
        lambda hc, st, dex, rng: (hc, st, rng))


def slow_start_counter(st, refs):
    """effectState.counter of Slow Start holders refs [...] (0 = unset / deleted; also 0 for other abilities)."""
    if not SS:
        return jnp.zeros(jnp.shape(refs), I32)
    from vgcjax.effects.abilities import FIELDS
    slot = [s for k, s, _ in FIELDS["slowstart"] if k == "counter"][0]
    r = jnp.clip(jnp.asarray(refs, I32), 0, 7)
    s = mget(st.mons.ability_state, r)
    return jnp.where(mget(st.mons.ability, r) == _aid("slowstart"), s[..., slot].astype(I32), 0)


def slow_start_start(st, r, on):
    """Slow Start onStart: '-start' pokemon 'ability: Slow Start'; effectState.counter = 5. Returns st."""
    if not SS:
        return st
    from vgcjax.battle import events as EV
    from vgcjax.effects import abilities as AB
    go = jnp.asarray(on) & (mget(st.mons.ability, jnp.clip(r, 0, 7)) == _aid("slowstart"))
    st = EV.emit(st, go, EV.EV_START, actor=r, move=_aeff("slowstart"), v1=-1)
    return AB.set_state_field(st, jnp.clip(r, 0, 7), "slowstart", "counter", 5, go)


def slow_start_residual(st, r, on):
    """Slow Start onResidual (order 28, subOrder 2): activeTurns and counter -> counter--; reaching 0 -> '-end'
    pokemon 'Slow Start' and delete counter. Returns st."""
    if not SS:
        return st
    from vgcjax.battle import events as EV
    from vgcjax.effects import abilities as AB
    r = jnp.clip(jnp.asarray(r, I32), 0, 7)
    c = slow_start_counter(st, r)
    go = jnp.asarray(on) & (mget(st.mons.active_turns, r) > 0) & (c > 0)
    st = AB.set_state_field(st, r, "slowstart", "counter", c - 1, go)
    # delete effectState.counter: clear its presence bit too (the abilityState projection lists present keys)
    from vgcjax.battle.util import mset
    from vgcjax.effects.abilities import FIELDS
    slot = [s_ for k, s_, _ in FIELDS["slowstart"] if k == "counter"][0]
    m = st.mons
    s = mget(m.ability_state, r)
    s = s.at[slot].set(0).at[3].set(s[3] & ~(1 << slot))
    st = st.replace(mons=m.replace(ability_state=mset(m.ability_state, r, s, go & (c == 1))))
    return EV.emit(st, go & (c == 1), EV.EV_END, actor=r, move=_aeff("slowstart"), v1=-1)


def slow_start_end(st, refs, on):
    """Slow Start onEnd: not beingCalledBack and counter -> '-end' pokemon 'Slow Start' '[silent]' (END: the oracle
    keeps it). refs [N], on bool[N]. Returns st."""
    if not SS:
        return st
    from vgcjax.battle import events as EV
    refs = jnp.clip(jnp.asarray(refs, I32), 0, 7)
    go = jnp.broadcast_to(jnp.asarray(on), refs.shape) & (slow_start_counter(st, refs) > 0) & \
        ~mget(st.mons.being_called_back, refs)
    for i in range(refs.shape[0]):
        st = EV.emit(st, go[i], EV.EV_END, actor=refs[i], move=_aeff("slowstart"), v1=-1)
    return st


if SS:
    def _slow_half(ctx, h):
        """onModifyAtk (priority 5): effectState.counter -> chainModify(0.5)."""
        return slow_start_counter(ctx.st, h) > 0, jnp.asarray(2048, I32), None
    mod("ModifyAtk", _aeff("slowstart"), ps="data/abilities.ts slowstart.onModifyAtk")(_slow_half)


# ------------------------------------------------------------------ Battle Bond
def battle_bond(st, src, on):
    """Battle Bond onSourceAfterFaint(length, target, source, effect) (data/abilities.ts battlebond; with Moxie in
    battle/faint.py): source.bondTriggered -> return; the faint's effect a Move (`src` >= 0 only then); source species
    Greninja-Bond, source.hp, not transformed, foePokemonLeft() -> boost({atk: 1, spa: 1, spe: 1}, source, source,
    Battle Bond) ('-ability' X 'Battle Bond' 'boost' first), '-activate' source 'ability: Battle Bond',
    bondTriggered = true (a Pokemon property, kept across switches: Mons.hero_msg, which only Palafin's Zero to Hero
    otherwise uses). The onModifyMove half needs Greninja-Ash (Past: not in Champions). Returns st."""
    if _aid("battlebond") <= 0 or _sid("greninjabond") <= 0:
        return st
    from vgcjax.battle import events as EV
    from vgcjax.battle import move_pipeline as MP
    from vgcjax.battle.util import mset
    src = jnp.asarray(src, I32)
    r = jnp.clip(src, 0, 7)
    m = st.mons
    go = jnp.asarray(on) & (src >= 0) & (mget(m.ability, r) == _aid("battlebond")) & mget(m.is_active, r) & \
        ~mget(m.hero_msg, r) & (mget(m.species, r) == _sid("greninjabond")) & (mget(m.hp, r) > 0) & \
        ~mget(m.transformed, r) & (st.sides.pokemon_left[1 - r // 4] > 0)
    st, _ = MP.boost(st, r, jnp.asarray([1, 0, 1, 0, 1, 0, 0], I32), go, order=(0, 2, 4, 1, 3, 5, 6), source=r,
                     effect=_aeff("battlebond"), ab_msg=_aeff("battlebond"), simple=True)
    st = EV.emit(st, go, EV.EV_ACTIVATE, actor=r, move=_aeff("battlebond"))
    m = st.mons
    return st.replace(mons=m.replace(hero_msg=mset(m.hero_msg, r, True, go)))


# ------------------------------------------------------------------ Mirror Herb
# itemState (Mons.item_state i16[2], otherwise unused): [0] = boosts.atk | def << 4 | spa << 8 | spd << 12,
# [1] = spe | accuracy << 4 | evasion << 8 | ready << 12 (4 bits per stat, saturating: ERR_UNSUPPORTED_EFFECT past 15).
# The boosts object's key insertion order (battle.boost iterates it) is Mons.mh_order: 3-bit rank per stat.
MH = iid("mirrorherb") > 0
OPP = _aid("opportunist") > 0
FOEB = MH or OPP          # a foe-boost collector exists (the pending buffer is kept)
_MH_SKIP = tuple(e for e in ((ieff("mirrorherb") if MH else -1), (_aeff("opportunist") if _aid("opportunist") > 0
                                                                   else -1)) if e >= 0)


_SH4 = jnp.asarray([0, 4, 8, 12, 0, 4, 8], I32)
_SH3 = jnp.asarray([3 * k for k in range(7)], I32)
_LO4 = jnp.arange(7) < 4


def _mh_unpack(s):
    """item_state [..., 2] -> (vals i32[..., 7], ready bool[...])."""
    a = s[..., 0:1].astype(I32) & 0xFFFF
    b = s[..., 1:2].astype(I32) & 0xFFFF
    return (jnp.where(_LO4, a, b) >> _SH4) & 15, ((b[..., 0] >> 12) & 1) == 1


def _i16(x):
    return jnp.where(x >= 32768, x - 65536, x).astype(jnp.int16)


def _mh_pack(vals, ready):
    sh = vals << _SH4
    a = jnp.sum(jnp.where(_LO4, sh, 0), axis=-1)
    b = jnp.sum(jnp.where(_LO4, 0, sh), axis=-1) | (ready.astype(I32) << 12)
    return jnp.stack([_i16(a), _i16(b)], axis=-1)


def mirror_herb_ready(st, r):
    """effectState.ready of a Mirror Herb holder r (False for other items)."""
    if not MH:
        return jnp.zeros((), bool)
    r = jnp.clip(jnp.asarray(r, I32), 0, 7)
    return holds(st, r, "mirrorherb") & _mh_unpack(mget(st.mons.item_state, r))[1]


def mirror_herb_foe_after_boost(st, targets, amts, order, effect, go):
    """Mirror Herb onFoeAfterBoost(boost, target, source, effect) for one boost applied to targets [T] (amts
    i32[T, 7]: the capped deltas, canonical index; order i32[7] or None: the boost's key order): unless the effect is
    Opportunist or Mirror Herb, the positive keys are added to the pending boosts of the targets' foe side (Sides.mh_pend;
    the first pending boost's key order is kept), merged into the side's active holders' itemState at the herb's next
    trigger (mirror_herb_flush). This call is cheap (it is inlined at every boost site: compile size); the holders are
    those at the trigger, not at the boost (the pending boosts are cleared at each action's start). Opportunist
    (abilityState.boosts) shares the buffer. Returns st."""
    if not FOEB:
        return st
    if isinstance(effect, int) and effect in _MH_SKIP:
        return st
    targets = jnp.asarray(targets, I32)
    go = jnp.asarray(go) & (targets >= 0)
    if not isinstance(effect, int):
        for e in _MH_SKIP:
            go = go & (jnp.asarray(effect, I32) != e)
    amt = jnp.maximum(jnp.asarray(amts, I32), 0) * go[:, None].astype(I32)                 # [T, 7]
    foe = (targets >= 4).astype(I32)[:, None]                                               # target side
    by_side = jnp.stack([jnp.sum(amt * foe, axis=0), jnp.sum(amt * (1 - foe), axis=0)])   # holders of side s
    sd = st.sides
    first = jnp.max(sd.mh_pend, axis=-1, keepdims=True) <= 0
    order = jnp.arange(7, dtype=sd.mh_pos.dtype) if order is None else jnp.asarray(order).astype(sd.mh_pos.dtype)
    return st.replace(sides=sd.replace(mh_pend=sd.mh_pend + by_side.astype(sd.mh_pend.dtype),
                                       mh_pos=jnp.where(first, order[None, :], sd.mh_pos)))


def mirror_herb_clear(st, on):
    """Drop the pending boosts (each action's start)."""
    if not FOEB:
        return st
    sd = st.sides
    return st.replace(sides=sd.replace(mh_pend=jnp.where(jnp.asarray(on), 0, sd.mh_pend).astype(sd.mh_pend.dtype)))


def _merge(vals, ranks, amt, pos):
    """boostPlus[i] = (boostPlus[i] || 0) + boost[i] for amt > 0, new keys ranked after the present ones in key order
    (`pos` [2, 7]: the side's pending key positions). vals / ranks / amt [2, 4, 7]."""
    present = vals > 0
    new = (amt > 0) & ~present
    earlier = pos[:, None, :, None] < pos[:, None, None, :]                                # [2, 1, j, i]
    before = jnp.sum((new[..., :, None] & earlier).astype(I32), axis=-2)
    ranks = jnp.where(new, jnp.sum(present.astype(I32), axis=-1, keepdims=True) + before, ranks)
    return vals + amt, ranks


def _opp_unpack(a):
    """Opportunist abilityState (no declared FIELDS, so all 4 slots are free: the projection lists none, as PS's
    boosts object is nested): [0..1] = 4-bit values as item_state, [2..3] = 3-bit ranks (lo 16 | hi 5 bits)."""
    vals, _ = _mh_unpack(a[..., 0:2])
    rk = (a[..., 2].astype(I32) & 0xFFFF) | ((a[..., 3].astype(I32) & 0xFFFF) << 16)
    return vals, (rk[..., None] >> _SH3) & 7


def _opp_pack(vals, ranks):
    w = _mh_pack(vals, jnp.zeros(vals.shape[:-1], bool))
    rk = jnp.sum(ranks << _SH3, axis=-1)
    return jnp.concatenate([w, jnp.stack([_i16(rk & 0xFFFF), _i16((rk >> 16) & 0xFFFF)], axis=-1)], axis=-1)


def mirror_herb_flush(st, on):
    """Merge the pending foe boosts into every active (hp > 0) Mirror Herb holder (itemState: ready = true) and
    Opportunist holder (abilityState.boosts), then clear them. Returns st."""
    if not FOEB:
        return st
    from vgcjax.battle import errors as E
    from vgcjax.battle.util import or_flag
    on = jnp.asarray(on)
    m, sd = st.mons, st.sides
    pend = sd.mh_pend.astype(I32)                                                          # [2, 7]
    order = sd.mh_pos.astype(I32)                                                          # [2, 7] key order
    pos = jnp.zeros((2, 7), I32).at[jnp.arange(2)[:, None], order].set(jnp.arange(7, dtype=I32)[None, :])
    alive = on & m.is_active & (m.hp > 0)
    if MH:
        holder = alive & (m.item == iid("mirrorherb"))                                     # [2, 4]
        amt = jnp.where(holder[..., None], pend[:, None, :], 0)                            # [2, 4, 7]
        vals, ready = _mh_unpack(m.item_state)
        vals = jnp.where(ready[..., None], vals, 0)
        ranks = (m.mh_order.astype(I32)[..., None] >> _SH3) & 7
        vals, ranks = _merge(vals, ranks, amt, pos)
        upd = jnp.any(amt > 0, axis=-1)
        st = or_flag(st, E.ERR_UNSUPPORTED_EFFECT, jnp.any(upd[..., None] & (vals > 15)))
        vals = jnp.minimum(vals, 15)
        m = m.replace(item_state=jnp.where(upd[..., None], _mh_pack(vals, jnp.ones_like(upd)), m.item_state),
                      mh_order=jnp.where(upd, jnp.sum(ranks << _SH3, axis=-1).astype(m.mh_order.dtype), m.mh_order))
    if OPP:
        holder = alive & (m.ability == _aid("opportunist"))
        amt = jnp.where(holder[..., None], pend[:, None, :], 0)
        vals, ranks = _opp_unpack(m.ability_state)
        vals, ranks = _merge(vals, ranks, amt, pos)
        upd = jnp.any(amt > 0, axis=-1)
        st = or_flag(st, E.ERR_UNSUPPORTED_EFFECT, jnp.any(upd[..., None] & (vals > 15)))
        vals = jnp.minimum(vals, 15)
        m = m.replace(ability_state=jnp.where(upd[..., None], _opp_pack(vals, ranks), m.ability_state))
    return st.replace(mons=m, sides=sd.replace(mh_pend=jnp.where(on, 0, sd.mh_pend).astype(sd.mh_pend.dtype)))


def opportunist_use(st, r, on, flush=True):
    """Opportunist onAnySwitchIn (priority -3) / onAnyAfterMega / onAnyAfterMove / onResidual (order 29): effectState
    .boosts -> boost(boosts, holder) in key insertion order (effect Opportunist: '-ability' X 'Opportunist' 'boost'
    first), delete boosts. (A foe boost with no positive key leaves an empty, truthy boosts object: its boost({}) prints
    nothing.) Returns st."""
    if not OPP:
        return st
    from vgcjax.battle import move_pipeline as MP
    from vgcjax.battle.util import mset
    if flush:
        st = mirror_herb_flush(st, on)
    r = jnp.clip(jnp.asarray(r, I32), 0, 7)
    m = st.mons
    vals, ranks = _opp_unpack(mget(m.ability_state, r))
    go = jnp.asarray(on) & (mget(m.ability, r) == _aid("opportunist")) & jnp.any(vals > 0)
    order = jnp.argsort(jnp.where(vals > 0, ranks, 8 + jnp.arange(7)), stable=True).astype(I32)
    st, _ = MP.boost(st, r, vals, go, order=order, source=r, effect=_aeff("opportunist"),
                     ab_msg=_aeff("opportunist"), simple=True)
    m = st.mons
    return st.replace(mons=m.replace(ability_state=mset(m.ability_state, r, jnp.zeros_like(mget(m.ability_state, r)),
                                                        go)))


if OPP:
    handler(ids.HOOK_SWITCHIN, _aeff("opportunist"), prefix=ids.PFX_ANY,
            ps="data/abilities.ts opportunist.onAnySwitchIn (abilities.switch_in_vec -> opportunist_use)")(
        lambda hc, st, dex, rng: (hc, st, rng))
    handler(ids.HOOK_RESIDUAL, _aeff("opportunist"),
            ps="data/abilities.ts opportunist.onResidual (ability_reactions.residual)")(lambda hc, st, dex, rng: (hc, st, rng))

    def _opp_any(hc, st, dex, rng):
        """onAnyAfterMove / onAnyAfterMega."""
        return hc, opportunist_use(st, hc.holder, True), rng
    handler(ids.HOOK_AFTERMOVE, _aeff("opportunist"), prefix=ids.PFX_ANY,
            ps="data/abilities.ts opportunist.onAnyAfterMove")(_opp_any)
    handler(ids.HOOK_AFTERMEGA, _aeff("opportunist"), prefix=ids.PFX_ANY,
            ps="data/abilities.ts opportunist.onAnyAfterMega")(_opp_any)


def mirror_herb_use(st, r, on, flush=True):
    """onAnySwitchIn (priority -3) / onAnyAfterMega / onAnyAfterMove / onResidual (order 29): effectState.ready ->
    useItem() (alive and active): '-enditem', then onUse: boost(effectState.boosts, pokemon) in key insertion order
    ('[from] item: Mirror Herb'), the item consumed. Returns st."""
    if not MH:
        return st
    if flush:                 # the fieldEvent walks flush once per row instead (fieldevent.py)
        st = mirror_herb_flush(st, on)
    r = jnp.clip(jnp.asarray(r, I32), 0, 7)
    m = st.mons
    vals, ready = _mh_unpack(mget(m.item_state, r))
    go = jnp.asarray(on) & holds(st, r, "mirrorherb") & ready & (mget(m.hp, r) > 0) & mget(m.is_active, r)
    rk = mget(m.mh_order, r).astype(I32)
    ranks = jnp.stack([(rk >> (3 * k)) & 7 for k in range(7)])
    order = jnp.argsort(jnp.where(vals > 0, ranks, 8 + jnp.arange(7)), stable=True).astype(I32)
    return use_item(st, r, go, boosts=vals, boost_source=r, boost_order=order)


if MH:
    _mhh = handler
    _mhh(ids.HOOK_SWITCHIN, ieff("mirrorherb"), prefix=ids.PFX_ANY,
         ps="data/mods/champions/items.ts mirrorherb.onAnySwitchIn (fieldevent -> mirror_herb_use)")(
        lambda hc, st, dex, rng: (hc, st, rng))
    _mhh(ids.HOOK_RESIDUAL, ieff("mirrorherb"), ps="data/mods/champions/items.ts mirrorherb.onResidual (items.residual)")(
        lambda hc, st, dex, rng: (hc, st, rng))

    def _mh_any(hc, st, dex, rng):
        """onAnyAfterMove / onAnyAfterMega: ready -> useItem()."""
        return hc, mirror_herb_use(st, hc.holder, True), rng
    _mhh(ids.HOOK_AFTERMOVE, ieff("mirrorherb"), prefix=ids.PFX_ANY,
         ps="data/mods/champions/items.ts mirrorherb.onAnyAfterMove")(_mh_any)
    _mhh(ids.HOOK_AFTERMEGA, ieff("mirrorherb"), prefix=ids.PFX_ANY,
         ps="data/mods/champions/items.ts mirrorherb.onAnyAfterMega")(_mh_any)


# ------------------------------------------------------------------ Conversion
if getattr(ids, "MOVE_CONVERSION", -1) > 0:
    @handler(ids.HOOK_HIT, ids.MOVE_BASE + ids.MOVE_CONVERSION - 1, ps="data/moves.ts conversion.onHit")
    def conversion_hit(hc, st, dex, rng):
        """type = the type of the target's first move slot; target.hasType(type) (setType cannot fail: no
        Terastallization in Champions) -> false (the did-nothing '-fail'); else setType(type) (addedType cleared),
        '-start' target 'typechange' Type (START move = Conversion, v2 = 1, as Soak)."""
        from vgcjax.battle import events as EV
        from vgcjax.battle import results as RS
        from vgcjax.battle.util import mset
        t = jnp.clip(hc.target, 0, 7)
        m = st.mons
        mt = dex.move_type[mget(m.move_ids, t)[0].astype(I32)].astype(I32)
        ty = mget(m.types, t).astype(I32)
        has = (ty[0] == mt) | (ty[1] == mt) | (mget(m.added_type, t).astype(I32) == mt)
        new = jnp.stack([mt, jnp.int32(-1)]).astype(m.types.dtype)
        m = m.replace(types=mset(m.types, t, new, ~has), added_type=mset(m.added_type, t, 0, ~has))
        st = EV.emit(st.replace(mons=m), ~has, EV.EV_START, actor=t, move=ids.MOVE_BASE + ids.MOVE_CONVERSION - 1,
                     v1=-1, v2=1)
        return hc.ret(RS.R(RS.BOOL, 0), has), st, rng


# ------------------------------------------------------------------ Conversion 2
# this.dex.types.names() order (Champions, PS dd7a835): alphabetical, Stellar included (it resists nothing)
_C2_ORDER = tuple(getattr(ids, f"TYPE_{n.upper()}") for n in ("Bug", "Dark", "Dragon", "Electric", "Fairy", "Fighting",
                                                               "Fire", "Flying", "Ghost", "Grass", "Ground", "Ice",
                                                               "Normal", "Poison", "Psychic", "Rock", "Steel", "Water"))

if getattr(ids, "MOVE_CONVERSION2", -1) > 0 and "MOVE_CONVERSION2_TYPE" in ids.DRAW_KINDS:
    @handler(ids.HOOK_HIT, ids.MOVE_BASE + ids.MOVE_CONVERSION2 - 1, ps="data/moves.ts conversion2.onHit")
    def conversion2_hit(hc, st, dex, rng):
        """onHit(target, source): !target.lastMoveUsed -> false; attackType = lastMoveUsed.type (after ModifyType:
        Mons.last_move_used_type); possibleTypes = types.names() the source lacks (hasType: types + addedType) whose
        damageTaken[attackType] is 2 (resist) or 3 (immune); none -> false; sample(possibleTypes)
        (MOVE_CONVERSION2_TYPE: actor = source, target = target, subject = the move; ADR-110); source.setType(type)
        (cannot fail: no Terastallization) -> '-start' source 'typechange' Type (START move = Conversion 2, v2 = 1).
        A false result is the did-nothing '-fail'."""
        from vgcjax.battle import common as C
        from vgcjax.battle import events as EV
        from vgcjax.battle import results as RS
        from vgcjax.battle.util import mset
        from vgcjax.core import rng as R
        t = jnp.clip(hc.target, 0, 7)
        u = jnp.clip(hc.source, 0, 7)
        m = st.mons
        used = mget(m.last_move_used, t) > 0
        at = mget(m.last_move_used_type, t).astype(I32)
        order = jnp.asarray(_C2_ORDER, I32)
        code = dex.type_damage_taken[order, jnp.clip(at, 0, dex.type_damage_taken.shape[1] - 1)].astype(I32)
        ty = mget(m.types, u).astype(I32)
        has = (order == ty[0]) | (order == ty[1]) | (order == mget(m.added_type, u).astype(I32))
        ok = ((code == 2) | (code == 3)) & ~has & (at > 0) & (at != ids.TYPE_TYPELESS)
        n = jnp.sum(ok.astype(I32))
        go = used & (n > 0)
        key = C.dkey(st, ids.DK_MOVE_CONVERSION2_TYPE, actor=u, target=t,
                     subject=ids.MOVE_BASE + ids.MOVE_CONVERSION2 - 1)
        i, rng = R.sample(rng, key, n, active=go)
        rank = jnp.cumsum(ok.astype(I32)) - 1
        new_t = jnp.sum(jnp.where(ok & (rank == i), order, 0))
        new = jnp.stack([new_t, jnp.int32(-1)]).astype(m.types.dtype)
        m = m.replace(types=mset(m.types, u, new, go), added_type=mset(m.added_type, u, 0, go))
        st = EV.emit(st.replace(mons=m), go, EV.EV_START, actor=u, move=ids.MOVE_BASE + ids.MOVE_CONVERSION2 - 1,
                     v1=-1, v2=1)
        return hc.ret(RS.R(RS.BOOL, 0), ~go), st, rng
