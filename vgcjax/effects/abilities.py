"""Abilities, first batch (05 §4 step 4 setters; M4 framework): switch-in abilities (onStart run as the SwitchIn
handler, PS sim/battle.ts:1025-1036 getCallback) and Pressure's DeductPP.

PS: data/abilities.ts (Champions overrides in data/mods/champions/abilities.ts: none for this batch). Ability state
fields (abilityState keys shown by the projection) are declared with `fields` and live in mons.ability_state
(slots 0..2, presence bits in slot 3).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from vgcjax.battle import events as EV
from vgcjax.battle.util import mget, mset
from vgcjax.data import ids
from vgcjax.effects import conditions as CO
from vgcjax.effects.hooks import handler

I16, I32 = jnp.int16, jnp.int32
FIELDS: dict[str, list[tuple[str, int, str]]] = {}      # ability id -> [(key, slot, kind)]


def fields(name, *spec):
    """Declare abilityState keys of ability `name`: (key, kind) pairs -> slots 0.. (presence bits in slot 3)."""
    FIELDS[name] = [(k, i, kind) for i, (k, kind) in enumerate(spec)]


def aid(name):
    return getattr(ids, f"ABILITY_{name.upper()}", -1)


def aeff(name):
    """EffectId of an ability."""
    return ids.ABILITY_BASE + aid(name) - 1


def is_ability_effect(eff):
    eff = jnp.asarray(eff, I32)
    return (eff >= ids.ABILITY_BASE) & (eff < ids.ABILITY_BASE + len(ids.ABILITIES) - 1)


def state_field(st, ref, name, key):
    slot = [s for k, s, _ in FIELDS[name] if k == key][0]
    return mget(st.mons.ability_state, ref)[slot]


def set_state_field(st, ref, name, key, value, on):
    slot = [s for k, s, _ in FIELDS[name] if k == key][0]
    m = st.mons
    s = mget(m.ability_state, ref)
    s = s.at[slot].set(jnp.asarray(value, I16)).at[3].set(s[3] | (1 << slot))
    return st.replace(mons=m.replace(ability_state=mset(m.ability_state, ref, s, on)))


SWITCH_IN = ("drought", "drizzle", "sandstream", "snowwarning", "electricsurge", "grassysurge", "psychicsurge",
             "mistysurge", "cloudnine", "intimidate", "pressure", "unnerve", "frisk", "fairyaura", "hospitality", "trace",
             "moldbreaker", "supremeoverlord",                 # these two: effects/batch_reactive.py switch_in
             "zerotohero",                                     # effects/batch8c.py (onSwitchIn)
             "specialorder", "download", "costar", "slowstart")  # effects/batch_md.py (Reg M-D)
WEATHER_SETTERS = {"drought": "sunnyday", "drizzle": "raindance", "sandstream": "sandstorm", "snowwarning": "snowscape"}
TERRAIN_SETTERS = {"electricsurge": "electricterrain", "grassysurge": "grassyterrain", "psychicsurge": "psychicterrain",
                   "mistysurge": "mistyterrain"}
fields("cloudnine", ("ending", "bool"))
fields("unnerve", ("unnerved", "bool"))
fields("trace", ("seek", "bool"))
fields("protean", ("protean", "bool"))     # effects/batch_copy.py
fields("libero", ("libero", "bool"))


def _noop(hc, st, dex, rng):
    return hc, st, rng


# the SwitchIn / End handlers are registered for the static candidate lists (effects/static.py) but run undispatched
# through switch_in_vec / end_vec: one masked pass instead of a lax.switch whose every branch carries the whole state
for _a in SWITCH_IN:
    if aid(_a) > 0:
        handler(ids.HOOK_SWITCHIN, aeff(_a), ps=f"data/abilities.ts {_a}.onStart (switch_in_vec)")(_noop)


def _ability_msg(st, on, ref, name, boost=False):
    return EV.emit(st, on, EV.EV_ABILITY, actor=ref, move=aeff(name), flags=EV.F_BOOST if boost else 0)


def _table(mapping, value_fn):
    t = [0] * (len(ids.ABILITIES) + 1)
    for a, v in mapping.items():
        if aid(a) > 0 and v in ids.CONDITIONS:
            t[aid(a)] = value_fn(v)
    return jnp.array(t, I32)


def switch_in_vec(st, dex, rng, u, on, start=False, _traced=False):
    """The SwitchIn handler (onStart, or onSwitchIn when defined) of holder u's ability, for the abilities of
    SWITCH_IN (data/abilities.ts):
      Drought / Drizzle / Sand Stream / Snow Warning: this.field.setWeather(w) (source = holder, sourceEffect = the
        ability; the Groudon / Kyogre primal-orb exception cannot occur in Reg M-C);
      Electric / Grassy / Psychic / Misty Surge: this.field.setTerrain(t);
      Cloud Nine onSwitchIn: '-ability' X 'Cloud Nine', onStart: abilityState.ending = false, eachEvent('WeatherChange')
        (no Reg M-C handler);
      Intimidate: '-ability' X 'Intimidate' 'boost' once, then per unfainted adjacent foe (slot order)
        boost({atk: -1}, target, pokemon, null, isSecondary) (Substitute: '-immune', M3);
      Pressure: '-ability' X 'Pressure';
      Unnerve: unless effectState.unnerved, '-ability' X 'Unnerve' and unnerved = true;
      Frisk: per unfainted foe holding an item, '-item' target item '[from] ability: Frisk' '[of] pokemon'.
    start=True: singleEvent('Start', ability) (setAbility after a forme change) runs onStart instead of onSwitchIn,
    which differs only for Cloud Nine (no '-ability' line). Returns (st, rng)."""
    from vgcjax.battle import move_pipeline as MP
    from vgcjax.effects import terrain as TR
    from vgcjax.effects import weather as WE
    on = jnp.asarray(on)
    u = jnp.asarray(u, I32)
    r = jnp.clip(u, 0, 7)
    started = jnp.asarray(start)
    if not start:     # Imposter onSwitchIn: transformInto -> setAbility -> Start(the copied ability), run below
        from vgcjax.effects import batch_copy as BC
        st, imp = BC.imposter(st, dex, r, on)
        started = started | imp
    ab = mget(st.mons.ability, r).astype(I32)
    is_ = lambda name: on & (ab == aid(name)) if aid(name) > 0 else jnp.zeros((), bool)  # noqa: E731
    src_eff = ids.ABILITY_BASE + ab - 1
    wc = _table(WEATHER_SETTERS, CO.cid)[ab]
    st, rng, _ = WE.set_weather(st, dex, rng, wc, on & (wc > 0), source=u, source_effect=src_eff)
    tc = _table(TERRAIN_SETTERS, CO.cid)[ab]
    st, rng, _ = TR.set_terrain(st, dex, rng, tc, on & (tc > 0), source=u, source_effect=src_eff)
    c9 = is_("cloudnine")
    st = _ability_msg(st, c9 & ~started, u, "cloudnine")
    if aid("cloudnine") > 0:
        st = set_state_field(st, r, "cloudnine", "ending", 0, c9)
    st = _ability_msg(st, is_("pressure"), u, "pressure")
    st = _ability_msg(st, is_("fairyaura"), u, "fairyaura")              # Fairy Aura onStart: '-ability' X 'Fairy Aura'
    if aid("hospitality") > 0:                       # Hospitality onStart: heal(ally.baseMaxhp / 4, ally, pokemon)
        from vgcjax.effects import statuses as STS
        side, pos = r // 4, MP.position(st, r)
        ab_ = st.sides.active[side, jnp.clip(1 - pos, 0, 1)].astype(I32)
        ally = side * 4 + jnp.maximum(ab_, 0)
        ok = is_("hospitality") & (ab_ >= 0) & (pos >= 0) & ~mget(st.mons.fainted, ally) & (mget(st.mons.hp, ally) > 0)
        st, rng = STS.effect_heal(st, dex, rng, ally, mget(st.mons.maxhp, ally) // 4, aeff("hospitality"), ok)
    if aid("unnerve") > 0:
        un = is_("unnerve")
        done = (state_field(st, r, "unnerve", "unnerved") != 0) & ((mget(st.mons.ability_state, r)[3] & 1) == 1)
        st = _ability_msg(st, un & ~done, u, "unnerve")
        st = set_state_field(st, r, "unnerve", "unnerved", 1, un & ~done)
    fs = 1 - r // 4
    act = st.sides.active[fs].astype(I32)
    frefs = fs * 4 + jnp.maximum(act, 0)
    foe_up = (act >= 0) & ~mget(st.mons.fainted, frefs)
    intim = is_("intimidate")
    alive = foe_up & (mget(st.mons.hp, frefs) > 0) & intim
    st = _ability_msg(st, jnp.any(alive), u, "intimidate", boost=True)
    d = jnp.zeros(7, I32).at[0].set(-1)
    def intim_body(j, st):                     # per adjacent foe in slot order (one traced boost)
        # target.volatiles['substitute'] -> '-immune' target, else boost({atk: -1}, target, pokemon, null, true)
        subd = CO.has_volatile(st, frefs[j], CO.cid("substitute")) if "substitute" in ids.CONDITIONS else False
        st = EV.emit(st, alive[j] & subd, EV.EV_IMMUNE, actor=frefs[j])
        from vgcjax.effects import batch_md as BMD        # Adrenaline Orb onAfterBoost (Reg M-D)
        ac = BMD.intimidate_atk_capped(st, frefs[j])
        st, _ = MP.boost(st, frefs[j], d, alive[j] & ~subd, primary=True, source=u, effect=aeff("intimidate"))
        return BMD.adrenaline_orb(st, frefs[j], ac, alive[j] & ~subd)
    st = jax.lax.fori_loop(0, 2, intim_body, st)
    frisk = is_("frisk")
    for j in range(2):
        it = mget(st.mons.item, frefs[j]).astype(I32)
        st = EV.emit(st, frisk & foe_up[j] & (it > 0), EV.EV_ITEM, actor=frefs[j], target=u,
                     move=ids.ITEM_BASE + it - 1, v1=aeff("frisk"), flags=EV.F_FROM_ABILITY)
    from vgcjax.effects import batch_md as BMD            # Special Order / Download onStart (Reg M-D)
    st = BMD.start_boosts(st, r, ab, on)
    st, rng = BMD.commander_update(st, dex, rng, r, is_("commander"))   # Commander onStart / onAnySwitchIn
    st = BMD.costar(st, r, is_("costar"))                               # Costar onStart
    st = BMD.slow_start_start(st, r, is_("slowstart"))                  # Slow Start onStart
    if not start:                                       # Opportunist onAnySwitchIn (no onStart: not for setAbility)
        st = BMD.opportunist_use(st, r, is_("opportunist") & ~started, flush=False)
    from vgcjax.effects import batch_reactive as BR       # Mold Breaker / Supreme Overlord onStart
    st = BR.switch_in(st, r, ab, on)
    from vgcjax.effects import batch7b as B7              # Gluttony onStart
    st = B7.switch_in(st, r, ab, on)
    from vgcjax.effects import batch9c as B9C             # Curious Medicine onStart
    st = B9C.curious_medicine(st, r, ab, on)
    from vgcjax.effects import batch8c as B8C             # Zero to Hero onSwitchIn (no onStart)
    st = B8C.zero_to_hero_in(st, dex, r, on & ~started)
    if aid("trace") > 0 and not _traced:      # Trace onStart: seek = true (no No Ability / Ability Shield in Reg
        tr = is_("trace")                     # M-C), then singleEvent('Update')
        st = set_state_field(st, r, "trace", "seek", 1, tr)
        st, rng = trace_update(st, dex, rng, r, tr)
    return st, rng


def trace_update(st, dex, rng, u, on):
    """Trace onUpdate: effectState.seek and an adjacent unfainted foe whose ability has no 'notrace' flag ->
    sample(possibleTargets) (ABILITY_TRACE_TARGET, holder, 'trace'), pokemon.setAbility(target's ability, target):
    cantsuppress -> false; runEvent('SetAbility') (no Reg M-C handler); End(Trace) (none); ability = it, a new
    abilityState (effectOrder++); '-ability' X Ability 'Trace' '[from] ability: Trace' '[of] target'; Start(it).
    Returns (st, rng)."""
    from vgcjax.battle import common as C
    from vgcjax.core import rng as R
    if aid("trace") <= 0:
        return st, rng
    r = jnp.clip(jnp.asarray(u, I32), 0, 7)
    m = st.mons
    seek = (state_field(st, r, "trace", "seek") != 0) & ((mget(m.ability_state, r)[3] & 1) == 1)
    go = jnp.asarray(on) & (mget(m.ability, r) == aid("trace")) & seek & (mget(m.hp, r) > 0)
    fs = 1 - r // 4
    act = st.sides.active[fs].astype(I32)
    frefs = fs * 4 + jnp.maximum(act, 0)
    fab = mget(m.ability, frefs).astype(I32)
    ok = (act >= 0) & ~mget(m.fainted, frefs) & (mget(m.hp, frefs) > 0) & \
        ((dex.ability_flags[fab].astype(I32) & ids.AF_NOTRACE) == 0) & (fab > 0)
    go = go & jnp.any(ok)
    key = C.dkey(st, ids.DK_ABILITY_TRACE_TARGET, actor=r, subject=aeff("trace"))
    # sample(possibleTargets): an index draw over the filtered adjacent foes, in side.active order
    n = jnp.sum(ok.astype(I32))
    i, rng = R.sample(rng, key, n, active=go)
    rank = jnp.cumsum(ok.astype(I32)) - 1
    tgt = jnp.clip(jnp.where(ok[0] & (rank[0] == i), frefs[0], frefs[1]), 0, 7)
    new = mget(m.ability, tgt).astype(I32)
    cant = ((dex.ability_flags[new].astype(I32) | dex.ability_flags[aid("trace")].astype(I32)) &
            ids.AF_CANTSUPPRESS) != 0
    go = go & ~cant
    meta = st.meta
    m = m.replace(ability=mset(m.ability, r, new.astype(m.ability.dtype), go),
                  ability_state=mset(m.ability_state, r, jnp.zeros_like(mget(m.ability_state, r)), go),
                  ability_state_of=mset(m.ability_state_of, r, new.astype(m.ability_state_of.dtype), go),
                  ability_seq=mset(m.ability_seq, r, meta.effect_seq, go))
    st = CO.next_effect_order(st.replace(mons=m), go)
    st = EV.emit(st, go, EV.EV_ABILITY, actor=r, move=ids.ABILITY_BASE + new - 1)
    return switch_in_vec(st, dex, rng, r, go, start=True, _traced=True)


def end_vec(st, refs, on):
    """singleEvent('End', ability) for refs [N] at once: Cloud Nine onEnd (abilityState.ending = true;
    eachEvent('WeatherChange'): no Reg M-C handler), Unnerve onEnd (unnerved = false), Unburden onEnd
    (removeVolatile('unburden'), data/abilities.ts unburden.onEnd), Illusion onEnd (data/abilities.ts:2077-2088:
    pokemon.illusion && !beingCalledBack -> 'replace' + '-end' X 'Illusion'; effects/batch_forme.py; a fainted mon's
    illusion is already null, a switching-out one is beingCalledBack: so in practice setAbility, e.g. Worry Seed)."""
    refs = jnp.clip(jnp.asarray(refs, I32), 0, 7)
    on = jnp.asarray(on)
    if aid("illusion") > 0:
        from vgcjax.effects import batch_forme as BF
        onb = jnp.broadcast_to(on, refs.shape)
        for i in range(refs.shape[0]):
            st = BF.illusion_damaging_hit(st, refs[i], onb[i])
    m = st.mons
    ab = mget(m.ability, refs)
    s = mget(m.ability_state, refs)                                   # [N, 4]
    for name, key, val in (("cloudnine", "ending", 1), ("unnerve", "unnerved", 0)):
        if aid(name) <= 0:
            continue
        slot = [sl for k, sl, _ in FIELDS[name] if k == key][0]
        hit = (on & (ab == aid(name)))[:, None]
        s = jnp.where(hit, s.at[:, slot].set(val).at[:, 3].set(s[:, 3] | (1 << slot)), s)
    from vgcjax.battle.util import mset_many
    st = st.replace(mons=m.replace(ability_state=mset_many(m.ability_state, refs, s, on)))
    # Unburden onEnd: removeVolatile('unburden') (no message; matters before Baton Pass' copy / Skill Swap)
    if aid("unburden") > 0 and "unburden" in ids.CONDITIONS:
        import numpy as np
        k = CO.cid("unburden") - ids.VOL_BASE
        m = st.mons
        words = mget(m.vol_bits, refs)                                # [N, WV]
        words = words.at[:, k // 32].set(words[:, k // 32] & ~np.uint32(1 << (k % 32)))
        hit = jnp.broadcast_to(on, refs.shape) & (ab == aid("unburden"))
        st = st.replace(mons=m.replace(vol_bits=mset_many(m.vol_bits, refs, words, hit)))
    # Flash Fire: no onEnd in Champions (data/mods/champions/abilities.ts flashfire, PS dd7a835: the boost is
    # permanent; the volatile only leaves with the mon)
    from vgcjax.effects import batch_md as BMD            # Slow Start onEnd (Reg M-D)
    st = BMD.slow_start_end(st, refs, on)
    from vgcjax.effects import batch_reactive as BR       # Supreme Overlord onEnd
    return BR.ability_end(st, refs, on)


def pressure_extra_pp(st, dex, u, move, targets, on):
    """runEvent('DeductPP', source, pokemon, move) over pressureTargets (sim/battle-actions.ts:533-548,
    sim/pokemon.ts getMoveTargets): Pressure onDeductPP returns 1 unless the target is an ally. pressureTargets =
    targets (side / field moves: alliesAndSelf + foes(true) for 'all', none for foeSide; the foes for mustpressure
    moves). Returns the extra PP to deduct."""
    p = aid("pressure")
    if p <= 0:
        return jnp.zeros((), I32)
    m = st.mons
    us = jnp.clip(u, 0, 7) // 4
    t = jnp.clip(targets, 0, 7)
    from_targets = (targets >= 0) & (mget(m.ability, t) == p) & ((t // 4) != us)
    n = jnp.sum(from_targets.astype(I32))
    tt = dex.move_target[move]
    fs = 1 - us
    act = st.sides.active[fs].astype(I32)
    frefs = fs * 4 + jnp.maximum(act, 0)
    # foes(true) for 'all' includes fainted foes, whose handlers runEvent skips (inactive: ignoringAbility)
    foes = (act >= 0) & mget(m.is_active, frefs) & ~mget(m.fainted, frefs) & (mget(m.ability, frefs) == p)
    nf = jnp.sum(foes.astype(I32))
    n = jnp.where(tt == ids.TARGET_ALL, nf, jnp.where(
        (tt == ids.TARGET_FOESIDE) | (tt == ids.TARGET_ALLYSIDE) | (tt == ids.TARGET_ALLYTEAM), 0, n))
    w, b = ids.MF_MUSTPRESSURE
    must = ((dex.move_flags[move, w] >> b) & 1) == 1
    n = jnp.where(must, nf, n)
    return jnp.where(on, n, 0)




# ------------------------------------------------------------------ Unburden
def unburden(st, ref, on):
    """Unburden onAfterUseItem (the holder's own item used / eaten) and onTakeItem (runEvent('TakeItem') on the holder:
    the ability handler (subOrder 7) runs before the item's own onTakeItem (8), so even a blocked take counts):
    addVolatile('unburden') (no message). Its onModifySpe is in battle/common.py spe_chain."""
    if aid("unburden") <= 0 or "unburden" not in ids.CONDITIONS:
        return st
    r = jnp.clip(jnp.asarray(ref, I32), 0, 7)
    go = jnp.asarray(on) & (mget(st.mons.ability, r) == aid("unburden"))
    return CO.add_plain_volatile(st, r, CO.cid("unburden"), go)


# the status-immunity abilities' onUpdate: pokemon.status in the list -> '-activate' X 'ability: X', cureStatus()
# ('-curestatus' X status '[msg]'). PS data/abilities.ts immunity / insomnia / limber / magmaarmor / pastelveil:3199-3204
# / thermalexchange / vitalspirit / waterbubble / waterveil onUpdate
STATUS_CURE_UPDATE = {"immunity": ("psn", "tox"), "insomnia": ("slp",), "limber": ("par",), "magmaarmor": ("frz",),
                      "pastelveil": ("psn", "tox"), "thermalexchange": ("brn",), "vitalspirit": ("slp",),
                      "waterbubble": ("brn",), "waterveil": ("brn",)}
_STATUS_ID = {"brn": ids.COND_BRN, "par": ids.COND_PAR, "psn": ids.COND_PSN, "tox": ids.COND_TOX, "slp": ids.COND_SLP,
              "frz": ids.COND_FRZ}


def status_cure_update(st, r, on):
    """onUpdate (subOrder 7) of the status-immunity abilities for active mon `r` (berries.update's loop). Returns st."""
    from vgcjax.effects import statuses as STS
    live = [(n, sts) for n, sts in STATUS_CURE_UPDATE.items() if aid(n) > 0]
    if not live:
        return st
    r = jnp.clip(jnp.asarray(r, I32), 0, 7)
    ab, status = mget(st.mons.ability, r).astype(I32), mget(st.mons.status, r).astype(I32)
    go = jnp.zeros((), bool)
    eff = jnp.asarray(-1, I32)
    for n, sts in live:
        hit = (ab == aid(n)) & jnp.any(jnp.asarray([_STATUS_ID[x] for x in sts], I32) == status)
        go = go | hit
        eff = jnp.where(hit, aeff(n), eff)
    go = jnp.asarray(on) & go & (mget(st.mons.hp, r) > 0)
    st = EV.emit(st, go, EV.EV_ACTIVATE, actor=r, move=eff)
    return STS.cure_status(st, r, go)


def volatile_cure_update(st, dex, rng, r, on):
    """Own Tempo onUpdate (data/abilities.ts:3146-3151): confusion -> '-activate' X 'ability: Own Tempo',
    removeVolatile('confusion'). Oblivious onUpdate (:3010-3021): attract -> '-activate', removeVolatile, '-end' X
    'move: Attract' '[from] ability: Oblivious'; taunt -> '-activate', removeVolatile (taunt's own '-end').
    Reached when the volatile got past TryAddVolatile (e.g. a Mold Breaker attacker). Returns (st, rng)."""
    r = jnp.clip(jnp.asarray(r, I32), 0, 7)
    on = jnp.asarray(on) & (mget(st.mons.hp, r) > 0)
    ab = mget(st.mons.ability, r).astype(I32)
    if aid("owntempo") > 0 and "confusion" in ids.CONDITIONS:
        c = CO.cid("confusion")
        go = on & (ab == aid("owntempo")) & CO.has_volatile(st, r, c)
        st = EV.emit(st, go, EV.EV_ACTIVATE, actor=r, move=aeff("owntempo"))
        st, rng, _ = CO.remove_volatile(st, dex, rng, r, c, go)
    if aid("oblivious") > 0:
        for v in ("attract", "taunt"):
            if v not in ids.CONDITIONS:
                continue
            c = CO.cid(v)
            go = on & (ab == aid("oblivious")) & CO.has_volatile(st, r, c)
            st = EV.emit(st, go, EV.EV_ACTIVATE, actor=r, move=aeff("oblivious"))
            st, rng, _ = CO.remove_volatile(st, dex, rng, r, c, go)
            if v == "attract":
                st = EV.emit(st, go, EV.EV_END, actor=r, move=CO.eff("attract"), v1=aeff("oblivious"))
    return st, rng
