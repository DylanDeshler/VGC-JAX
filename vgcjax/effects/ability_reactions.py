"""Abilities that react to being hit or to boosts (data/abilities.ts; Champions overrides: Regenerator, Natural Cure
in data/mods/champions/abilities.ts). Undispatched masked passes called from the event sites (perf rule):
TryHit (move_pipeline.move_begin after the dispatched TryHit), DamagingHit (spread_move_hit), Hit (Anger Point),
AfterEachBoost / AfterBoost (boost_v), Flinch (volatiles.flinch), Residual (fieldevent walk), SwitchOut
(switching.switch_in).
"""
from __future__ import annotations

import jax.numpy as jnp

from vgcjax.battle import common as C
from vgcjax.battle import events as EV
from vgcjax.battle import results as RS
from vgcjax.battle.util import mget
from vgcjax.core import rng as R
from vgcjax.data import ids
from vgcjax.effects import conditions as CO
from vgcjax.effects.abilities import aeff, aid

I32 = jnp.int32


def _is(ab, name):
    return ab == aid(name) if aid(name) > 0 else jnp.zeros(jnp.shape(ab), bool)


def _flag(dex, move, flag):
    w, b = flag
    return ((dex.move_flags[move, w] >> b) & 1) == 1


# ------------------------------------------------------------------ TryHit (left to right; priority 1 then 0)
ABSORB = {"voltabsorb": "TYPE_ELECTRIC", "waterabsorb": "TYPE_WATER", "eartheater": "TYPE_GROUND",
          "dryskin": "TYPE_WATER"}        # Dry Skin onTryHit (data/abilities.ts:1099-1106): heal baseMaxhp / 4


def record_bounce(st, holder, u, move, on):
    """Magic Bounce's useMove(newMove, holder, {target: source}) is run after the bouncing move's hits (the step loop
    starts it next: vgcjax/battle/step.py); a second bounce in one move raises ERR_UNSUPPORTED_EFFECT."""
    from vgcjax.battle import errors as E
    from vgcjax.battle.util import or_flag
    sc = st.scratch
    on = jnp.asarray(on)
    st = or_flag(st, E.ERR_UNSUPPORTED_EFFECT, on & sc.bounce_pending)
    go = on & ~sc.bounce_pending
    sc = sc.replace(bounce_pending=sc.bounce_pending | go,
                    bounce_u=jnp.where(go, holder, sc.bounce_u).astype(sc.bounce_u.dtype),
                    bounce_move=jnp.where(go, move, sc.bounce_move).astype(sc.bounce_move.dtype),
                    bounce_tgt=jnp.where(go, u, sc.bounce_tgt).astype(sc.bounce_tgt.dtype))
    return st.replace(scratch=sc)


def magic_bounce_side(st, dex, u, move, target, on):
    """Magic Bounce onAllyTryHitSide: a reflectable side move aimed at a side with an unfainted, not semi-invulnerable
    holder that is not the user's ally -> bounced (the faster holder; move.hasBounced stops a second), null. Returns
    (st, blocked)."""
    if aid("magicbounce") <= 0:
        return st, jnp.zeros((), bool)
    m = st.mons
    ts = jnp.clip(target, 0, 7) // 4
    act = st.sides.active[ts].astype(I32)
    refs = ts * 4 + jnp.maximum(act, 0)
    hold = (act >= 0) & ~mget(m.fainted, refs) & (mget(m.hp, refs) > 0) & _is(mget(m.ability, refs), "magicbounce") & \
        ~CO.is_semi_invulnerable(st, refs) & (ts != jnp.clip(u, 0, 7) // 4)
    go = jnp.asarray(on) & jnp.any(hold) & _flag(dex, move, ids.MF_REFLECTABLE) & ~st.scratch.bounce_running
    spd = jnp.where(hold, mget(m.speed, refs).astype(I32) * 8 - refs, -(1 << 30))
    return record_bounce(st, refs[jnp.argmax(spd)], u, move, go), go


def try_hit(st, dex, rng, targets, tv, th, u, move, mtype):
    """runEvent('TryHit', targets, pokemon, move) for the abilities (after the dispatched protections, which have
    higher priority): Sap Sipper (priority 1), then Volt Absorb / Water Absorb / Earth Eater (heal 1/4 or
    '-immune'), Motor Drive (+1 Spe or '-immune'), Flash Fire (addVolatile or '-immune'), Soundproof, Bulletproof,
    Good as Gold ('-immune'), Telepathy (an ally's damaging move, '-activate'); each returns null. Targets whose
    relay is already falsy are skipped. Returns ((tags, vals), st, rng, acc_true) where acc_true: Flash Fire set
    move.accuracy = true (every later accuracy check passes)."""
    from vgcjax.battle import move_pipeline as MP
    from vgcjax.effects import batch_passive as BP
    from vgcjax.effects import statuses as STS
    tt, tvv = th
    m = st.mons
    cat = dex.move_category[move]
    acc_true = jnp.zeros((), bool)
    # the two boost reactions (Sap Sipper +1 Atk, Motor Drive +1 Spe) for every target in one boost (one ability
    # per mon, distinct targets); their messages are emitted in each target's turn below
    T = targets.shape[0]
    tcl = jnp.clip(targets, 0, 7)
    ab_all = mget(st.mons.ability, tcl)
    live0 = tv & RS.truthy((tt, tvv)) & (targets != u)
    sap_all = live0 & _is(ab_all, "sapsipper") & (mtype == ids.TYPE_GRASS)
    md_all = live0 & _is(ab_all, "motordrive") & (mtype == ids.TYPE_ELECTRIC)
    sd_all = live0 & _is(ab_all, "stormdrain") & (mtype == ids.TYPE_WATER)              # Storm Drain: +1 SpA
    lr_all = (live0 & _is(ab_all, "lightningrod") & (mtype == ids.TYPE_ELECTRIC)) | sd_all  # Lightning Rod: +1 SpA
    z = jnp.zeros((T, 7), I32)
    dlt = jnp.where(sap_all[:, None], z.at[:, 0].set(1), jnp.where(lr_all[:, None], z.at[:, 2].set(1),
                                                                   z.at[:, 4].set(1)))
    mb_any = jnp.zeros(T, bool)
    st, br_all, bmsgs = MP.boost_v(st, targets, dlt, sap_all | md_all | lr_all, source=u,
                                   ab_msg=jnp.where(sap_all, aeff("sapsipper"), jnp.where(
                                       lr_all, jnp.where(sd_all, aeff("stormdrain"), aeff("lightningrod")),
                                       aeff("motordrive"))), simple=True)  # +1
    for prio in (1, 0):
        for j in range(targets.shape[0]):
            t = jnp.clip(targets[j], 0, 7)
            live = tv[j] & RS.truthy((tt[j], tvv[j]))
            ab = mget(st.mons.ability, t)
            other = targets[j] != u
            if prio == 1:
                sap = sap_all[j]
                st = MP.emit_boost(st, bmsgs, t, j, mask=sap)
                st = EV.emit(st, sap & ~RS.truthy((br_all[0][j], br_all[1][j])), EV.EV_IMMUNE, actor=t,
                             v1=aeff("sapsipper"))
                # Magic Bounce onTryHit (priority 1): a reflectable move from another mon, not already bounced, the
                # holder not semi-invulnerable -> useMove(the move, holder, {target: source}), null (no message)
                mb = live & other & _is(ab, "magicbounce") & _flag(dex, move, ids.MF_REFLECTABLE) & \
                    ~st.scratch.bounce_running & ~CO.is_semi_invulnerable(st, t)
                st = record_bounce(st, t, u, move, mb)
                mb_any = mb_any.at[j].set(mb)
                st, oc = BP.overcoat_try_hit(st, dex, t, u, move, live)          # Overcoat (priority 1)
                hit = sap | mb | oc
            else:
                hit = jnp.zeros((), bool)
                for name, ty in ABSORB.items():
                    a = live & other & _is(ab, name) & (mtype == getattr(ids, ty))
                    hp, mx = mget(st.mons.hp, t), mget(st.mons.maxhp, t)
                    from vgcjax.effects import batch_damaging as BD    # heal()'s TryHeal: Heal Block
                    healed = a & (hp < mx) & (hp > 0) & ~BD.heal_blocked(st, t)
                    st, rng = STS.effect_heal(st, dex, rng, t, mx // 4, aeff(name), healed)
                    st = EV.emit(st, a & ~healed, EV.EV_IMMUNE, actor=t, v1=aeff(name))
                    hit = hit | a
                md = md_all[j] | lr_all[j]
                st = MP.emit_boost(st, bmsgs, t, j, mask=md)
                st = EV.emit(st, md & ~RS.truthy((br_all[0][j], br_all[1][j])), EV.EV_IMMUNE, actor=t,
                             v1=jnp.where(lr_all[j], jnp.where(sd_all[j], aeff("stormdrain"), aeff("lightningrod")),
                                          aeff("motordrive")))
                hit = hit | md
                if aid("flashfire") > 0 and "flashfire" in ids.CONDITIONS:
                    ff = live & other & _is(ab, "flashfire") & (mtype == ids.TYPE_FIRE)
                    st, rng, fr = CO.add_volatile(st, dex, rng, t, CO.cid("flashfire"), ff, source=u,
                                                  source_effect=aeff("flashfire"))
                    st = EV.emit(st, ff & ~RS.truthy(fr), EV.EV_IMMUNE, actor=t, v1=aeff("flashfire"))
                    hit = hit | ff
                    acc_true = acc_true | ff
                tnt = (move == getattr(ids, "MOVE_TAUNT", -1)) | (move == getattr(ids, "MOVE_ATTRACT", -1))
                for name, cond in (("oblivious", tnt), ("soundproof", other & _flag(dex, move, ids.MF_SOUND)),
                                   ("bulletproof", _flag(dex, move, ids.MF_BULLET)),
                                   ("sturdy", dex.move_ohko[move] > 0),                 # Sturdy onTryHit: OHKO
                                   ("goodasgold", other & (cat == ids.CAT_STATUS))):
                    a = live & _is(ab, name) & cond
                    st = EV.emit(st, a, EV.EV_IMMUNE, actor=t, v1=aeff(name))
                    hit = hit | a
                ally = (t // 4) == (jnp.clip(u, 0, 7) // 4)
                tp = live & other & ally & _is(ab, "telepathy") & (cat != ids.CAT_STATUS)
                st = EV.emit(st, tp, EV.EV_ACTIVATE, actor=t, move=aeff("telepathy"))
                hit = hit | tp
            tt = tt.at[j].set(jnp.where(hit, RS.NULL, tt[j]))
            tvv = tvv.at[j].set(jnp.where(hit, 0, tvv[j]))
    return (tt, tvv), st, rng, acc_true


# ------------------------------------------------------------------ DamagingHit
def damaging_hit_first(st, dex, rng, targets, damaged, u, move, hit_no):
    """Rough Skin (onDamagingHitOrder 1, before the other handlers of every target): contact ->
    this.damage(source.baseMaxhp / 8, source, target)."""
    from vgcjax.effects import statuses as STS
    contact = _flag(dex, move, ids.MF_CONTACT)
    for j in range(targets.shape[0]):
        t = jnp.clip(targets[j], 0, 7)
        rs = damaged[j] & contact & _is(mget(st.mons.ability, t), "roughskin")
        st, rng = STS.effect_damage(st, dex, rng, u, mget(st.mons.maxhp, u) // 8, aeff("roughskin"), rs, source=t)
        from vgcjax.effects import batch_reactive as BR              # Electromorphosis (onDamagingHitOrder 1)
        st, rng = BR.electromorphosis(st, dex, rng, t, damaged[j], u)
    return st, rng


def damaging_hit_boosts(st, dex, targets, damaged, u, move, mtype):
    """The holders' self-boost DamagingHit abilities for every target in one boost (one ability per mon, distinct
    targets): Stamina (+1 Def, source = attacker), Weak Armor (physical: -1 Def +2 Spe, self), Justified (Dark: +1
    Atk), Rattled (Dark / Bug / Ghost: +1 Spe), Thermal Exchange (Fire: +1 Atk). Returns (st, msgs, on[T]);
    damaging_hit emits target j's messages."""
    from vgcjax.battle import move_pipeline as MP
    tcl = jnp.clip(targets, 0, 7)
    ab = mget(st.mons.ability, tcl)
    cat = dex.move_category[move]
    sta = damaged & _is(ab, "stamina")
    wa = damaged & _is(ab, "weakarmor") & (cat == ids.CAT_PHYSICAL)
    jus = damaged & _is(ab, "justified") & (mtype == ids.TYPE_DARK)
    rat = damaged & _is(ab, "rattled") & ((mtype == ids.TYPE_DARK) | (mtype == ids.TYPE_BUG) | (mtype == ids.TYPE_GHOST))
    te = damaged & _is(ab, "thermalexchange") & (mtype == ids.TYPE_FIRE)
    wc = damaged & _is(ab, "watercompaction") & (mtype == ids.TYPE_WATER)     # Water Compaction: Water +2 Def
    z = jnp.zeros((targets.shape[0], 7), I32)
    d = jnp.where(sta[:, None], z.at[:, 1].set(1), jnp.where(wa[:, None], z.at[:, 1].set(-1).at[:, 4].set(2),
                  jnp.where((jus | te)[:, None], z.at[:, 0].set(1), jnp.where(wc[:, None], z.at[:, 1].set(2),
                                                                          z.at[:, 4].set(1)))))
    on = sta | wa | jus | rat | te | wc
    src = jnp.where(wa, tcl, u)
    st, _, msgs = MP.boost_v(st, targets, d, on, source=src, ab_msg=ids.ABILITY_BASE + ab - 1)
    return st, msgs, on


def damaging_hit(st, dex, rng, j, t, damaged, u, move, mtype, hit_no, bmsgs, b_on):
    """The remaining DamagingHit ability handlers of target t (after its status's): Static / Flame Body / Poison
    Point (contact, 3/10 -> source.trySetStatus), Effect Spore (contact, powder-immunity, random(100) < 11 slp / 21
    par / 30 psn), Spicy Spray (brn), Stamina (+1 Def), Weak Armor (physical: -1 Def +2 Spe, self), Gooey
    ('-ability', -1 Spe on the source, isSecondary), Justified (Dark +1 Atk), Rattled (Dark / Bug / Ghost +1 Spe);
    then the attacker's Poison Touch (onSourceDamagingHit: contact, 3/10, not vs Shield Dust). ABILITY_ONHIT_PROC
    draws: actor holder, target the other mon, subject the ability, hit. Returns (st, rng)."""
    from vgcjax.battle import move_pipeline as MP
    from vgcjax.core import typechart as TC
    from vgcjax.effects import statuses as STS
    tr = jnp.clip(t, 0, 7)
    ab = mget(st.mons.ability, tr)
    contact = _flag(dex, move, ids.MF_CONTACT)
    cat = dex.move_category[move]
    # one trySetStatus on the source for the holder's status ability (one ability per mon); draws stay per ability
    any_on = jnp.zeros((), bool)
    s_val = jnp.zeros((), I32)
    for name, status in (("static", ids.COND_PAR), ("flamebody", ids.COND_BRN), ("poisonpoint", ids.COND_PSN)):
        on = damaged & contact & _is(ab, name)
        key = C.dkey(st, ids.DK_ABILITY_ONHIT_PROC, actor=tr, target=u, subject=aeff(name), hit=hit_no)
        ok, rng = R.chance(rng, key, 3, 10, active=on)
        any_on = any_on | (on & ok)
        s_val = jnp.where(on & ok, status, s_val)
    if aid("effectspore") > 0:
        from vgcjax.effects import batch_passive as BP
        powder_ok = ~TC.status_immune(dex, ids.IMMUNITY_KEYS.index("powder"), mget(st.mons.types, u)) & \
            ~BP.overcoat(st, u)                                         # runStatusImmunity('powder'): Overcoat
        on = damaged & contact & _is(ab, "effectspore") & powder_ok & ~mget(st.mons.fainted, u)
        key = C.dkey(st, ids.DK_ABILITY_ONHIT_PROC, actor=tr, target=u, subject=aeff("effectspore"), hit=hit_no)
        r, rng = R.randint(rng, key, 0, 100, active=on)
        status = jnp.where(r < 11, ids.COND_SLP, jnp.where(r < 21, ids.COND_PAR, ids.COND_PSN))
        any_on = any_on | (on & (r < 30))
        s_val = jnp.where(on & (r < 30), status, s_val)
    sp = damaged & _is(ab, "spicyspray")
    any_on = any_on | sp
    s_val = jnp.where(sp, ids.COND_BRN, s_val)
    st, rng = _set_status(st, dex, rng, u, s_val, any_on, tr, ids.ABILITY_BASE + ab - 1)
    z = jnp.zeros(7, I32)
    st = MP.emit_boost(st, bmsgs, tr, j, mask=b_on[j])          # Stamina / Weak Armor / Justified / Rattled
    goo = damaged & contact & _is(ab, "gooey")
    st = EV.emit(st, goo, EV.EV_ABILITY, actor=tr, move=aeff("gooey"))
    st, _ = MP.boost(st, u, z.at[4].set(-1), goo, primary=True, source=tr, effect=aeff("gooey"))
    # Cursed Body: the attacker without 'disable', not Struggle (no Max / future moves): 3/10 ->
    # source.addVolatile('disable', holder) ('-start' source 'Disable' move '[from] ability: Cursed Body' '[of] holder')
    if aid("cursedbody") > 0 and "disable" in ids.CONDITIONS:
        cb = damaged & _is(ab, "cursedbody") & ~CO.has_volatile(st, u, CO.cid("disable")) & (move != ids.MOVE_STRUGGLE) & \
            ~_flag(dex, move, ids.MF_FUTUREMOVE)                  # Future Sight (effects/batch9b.py)
        key = C.dkey(st, ids.DK_ABILITY_ONHIT_PROC, actor=tr, target=u, subject=aeff("cursedbody"), hit=hit_no)
        ok, rng = R.chance(rng, key, 3, 10, active=cb)
        st, rng, _ = CO.add_volatile(st, dex, rng, u, CO.cid("disable"), cb & ok, source=tr,
                                     source_effect=aeff("cursedbody"))
    from vgcjax.effects import batch_passive as BP                     # Cute Charm (3/10 -> attract)
    st, rng = BP.cute_charm(st, dex, rng, tr, u, damaged, move, hit_no)
    # the attacker's Poison Touch runs after all of the target's handlers (move_pipeline: after Air Balloon)
    return st, rng


def poison_touch(st, dex, rng, t, on, u, move, hit_no, u_ab=None):
    """Poison Touch onSourceDamagingHit (data/abilities.ts:3372-3382). DamagingHit handlers sort by order, priority,
    target index, then insertion order (sim/battle.ts:796-797, :426-431: no speed): the target's own handlers (status,
    volatiles, ability, item: Air Balloon) come first, the source's onSource ones after. Contact, not vs Shield Dust, 3/10 ->
    target.trySetStatus('psn', source) (ABILITY_ONHIT_PROC: actor the attacker, target the hit mon). `u_ab`: the
    source's ability when runEvent collected the handlers (sim/battle.ts runEvent: no re-check of the holder's
    ability; a Mummy / Wandering Spirit target may have replaced it since: effects/batch9c.py). Returns (st, rng)."""
    if aid("poisontouch") <= 0:
        return st, rng
    tr = jnp.clip(jnp.asarray(t, I32), 0, 7)
    contact = _flag(dex, move, ids.MF_CONTACT)
    pt = jnp.asarray(on) & contact & _is(mget(st.mons.ability, u) if u_ab is None else u_ab, "poisontouch") & \
        ~_is(mget(st.mons.ability, tr), "shielddust")
    key = C.dkey(st, ids.DK_ABILITY_ONHIT_PROC, actor=u, target=tr, subject=aeff("poisontouch"), hit=hit_no)
    ok, rng = R.chance(rng, key, 3, 10, active=pt)
    st, rng = _set_status(st, dex, rng, tr, ids.COND_PSN, pt & ok, u, aeff("poisontouch"))
    return st, rng


def _set_status(st, dex, rng, ref, status, on, source, eff):
    """target.trySetStatus(status, source) with the ability as sourceEffect, messages emitted."""
    from vgcjax.effects import statuses as STS
    st, rng, _, msgs = STS.try_set_status_v(st, dex, rng, jnp.asarray(ref, I32)[None], status, jnp.asarray(on)[None],
                                            source, eff, 0)
    from vgcjax.effects import berries as BE
    st = STS.emit_status_msgs(st, msgs, 0, ref)
    return BE.after_set_status(st, dex, rng, msgs, 0, ref)


# ------------------------------------------------------------------ Flash Fire volatile (onModifyAtk / SpA mods)
def _flash_fire_mod(ctx, h):
    """flashfire condition (Champions, PS dd7a835: no hasAbility check): a Fire move -> chainModify(1.5)."""
    ok = jnp.broadcast_to(ctx.mtype == ids.TYPE_FIRE, jnp.shape(h))
    return ok, jnp.asarray(6144, I32), None


if aid("flashfire") > 0 and "flashfire" in ids.CONDITIONS:
    from vgcjax.effects import modifiers as MOD
    from vgcjax.effects.hooks import handler
    for _hk in ("ModifyAtk", "ModifySpA"):
        MOD.mod(_hk, CO.eff("flashfire"), ps=f"data/abilities.ts flashfire.condition.on{_hk}")(_flash_fire_mod)

    @handler(ids.HOOK_START, CO.eff("flashfire"), ps="data/abilities.ts flashfire.condition.onStart")
    def flashfire_start(hc, st, dex, rng):
        """'-start' target 'ability: Flash Fire'."""
        return hc, EV.emit(st, True, EV.EV_START, actor=hc.target, move=CO.eff("flashfire"), v1=-1), rng


# ------------------------------------------------------------------ Hit / Flinch / Residual / SwitchOut
def anger_point(st, t, crit, on):
    """onHit(target, source, move): a crit on a live holder -> boost({atk: 12}, target, target): '-setboost'
    target atk 6 '[from] ability: Anger Point'."""
    r = jnp.clip(t, 0, 7)
    go = jnp.asarray(on) & crit & _is(mget(st.mons.ability, r), "angerpoint") & (mget(st.mons.hp, r) > 0)
    m = st.mons
    b = mget(m.boosts, r)
    from vgcjax.battle.util import mset
    changed = go & (b[0] < 6)
    st = st.replace(mons=m.replace(boosts=mset(m.boosts, r, b.at[0].set(6), go),
                                   stats_raised_this_turn=mset(m.stats_raised_this_turn, r, True, changed)))
    st = EV.emit(st, changed, EV.EV_SETBOOST, actor=r, v1=0, v2=6, move=aeff("angerpoint"))
    from vgcjax.effects import batch_md as BMD          # AfterBoost: a foe's Mirror Herb
    return BMD.mirror_herb_foe_after_boost(st, r[None], jnp.zeros((1, 7), I32).at[0, 0].set(6 - b[0].astype(I32)),
                                           None, aeff("angerpoint"), changed)


def steadfast(st, r, on):
    """onFlinch: boost({spe: 1}) ('-ability' X 'Steadfast' 'boost')."""
    from vgcjax.battle import move_pipeline as MP
    go = jnp.asarray(on) & _is(mget(st.mons.ability, jnp.clip(r, 0, 7)), "steadfast")
    st, _ = MP.boost(st, r, jnp.zeros(7, I32).at[4].set(1), go, source=-2, ab_msg=aeff("steadfast"), simple=True)
    return st


if aid("speedboost") > 0:
    from vgcjax.effects.hooks import handler as _handler
    _handler(ids.HOOK_RESIDUAL, aeff("speedboost"), ps="data/abilities.ts speedboost.onResidual (residual)")(
        lambda hc, st, dex, rng: (hc, st, rng))


def residual(st, dex, rng, h, on):
    """The abilities' onResidual (fieldEvent walk, undispatched): Speed Boost (order 28: activeTurns -> +1 Spe),
    [C] Healer (effects/batch_passive.py)."""
    from vgcjax.battle import move_pipeline as MP
    r = jnp.clip(h, 0, 7)
    go = jnp.asarray(on) & _is(mget(st.mons.ability, r), "speedboost") & (mget(st.mons.active_turns, r) > 0)
    st, _ = MP.boost(st, r, jnp.zeros(7, I32).at[4].set(1), go, source=-2, ab_msg=aeff("speedboost"), simple=True)
    from vgcjax.effects import batch_passive as BP
    st, rng = BP.healer(st, dex, rng, r, on)                            # [C] Healer (order 5, sub 3)
    from vgcjax.effects import batch7b as B7                          # Shed Skin (order 5, sub 3)
    st, rng = B7.shed_skin(st, dex, rng, r, on)
    from vgcjax.effects import batch_md as BMD                        # Slow Start (order 28, subOrder 2)
    st = BMD.slow_start_residual(st, r, on)
    st = BMD.opportunist_use(st, r, on, flush=False)                   # Opportunist (order 29)
    from vgcjax.effects import batch_reactive as BR                   # Moody / Cud Chew (order 28, subOrder 2)
    return BR.residual(st, dex, rng, r, on)


def switch_out(st, dex, rng, r, on):
    """runEvent('SwitchOut', oldActive) for a live switch-out ([C] Regenerator: heal 1/3 with '-heal' X hp
    '[from] ability: Regenerator' '[silent]' when it healed; [C] Natural Cure: a status (not fnt) ->
    '-curestatus' X status '[from] ability: Natural Cure' '[silent]', clearStatus)."""
    from vgcjax.battle import faint as F
    from vgcjax.effects import statuses as STS
    r = jnp.clip(r, 0, 7)
    ab = mget(st.mons.ability, r)
    go = jnp.asarray(on)
    regen = go & _is(ab, "regenerator")
    hp, mx = mget(st.mons.hp, r), mget(st.mons.maxhp, r)
    st, healed = F.heal(st, r, mx // 3, regen)
    st = EV.emit_hp(st, regen & (healed > 0), EV.EV_HEAL, r, move=aeff("regenerator"), flags=EV.F_FROM)
    nc = go & _is(ab, "naturalcure") & (mget(st.mons.status, r) > 0)
    st = EV.emit(st, nc, EV.EV_CURESTATUS, actor=r, move=C.eff_cond(mget(st.mons.status, r)), v1=aeff("naturalcure"),
                 flags=EV.F_FROM_MOVE_CURE)
    st = STS.clear_status(st, r, nc)
    return st, rng


# ------------------------------------------------------------------ Armor Tail (runEvent('TryMove'))
ARMOR_TAIL_ALL_EXCEPTIONS = ("perishsong", "flowershield", "rototiller")


def armor_tail(st, dex, u, target, move, on):
    """Armor Tail onFoeTryMove (the move user is a foe of the holder): not a foeSide move, not an 'all' move (except
    Perish Song / Flower Shield / Rototiller); the move's target is on the holder's side or the move targets 'all',
    and move.priority > 0.1 (the modified priority) -> attrLastMove('[still]'), 'cant' holder 'ability: Armor Tail'
    move '[of] target', false. Two holders: the faster one's handler runs first (lowest ref on a speed tie).
    Returns (st, failed)."""
    from vgcjax.battle import move_pipeline as MP
    from vgcjax.battle import queue as Q
    if aid("armortail") <= 0 and aid("queenlymajesty") <= 0:
        return st, jnp.zeros((), bool)
    m = st.mons
    us = jnp.clip(u, 0, 7) // 4
    fs = 1 - us
    act = st.sides.active[fs].astype(I32)
    refs = fs * 4 + jnp.maximum(act, 0)
    fab = mget(m.ability, refs)                       # Queenly Majesty has the same onFoeTryMove
    hold = (act >= 0) & ~mget(m.fainted, refs) & (mget(m.hp, refs) > 0) & \
        ((fab == aid("armortail")) | (fab == aid("queenlymajesty")))
    tt = dex.move_target[move]
    exc = jnp.zeros((), bool)
    for n in ARMOR_TAIL_ALL_EXCEPTIONS:
        exc = exc | (move == getattr(ids, f"MOVE_{n.upper()}", -999))
    skip = (tt == ids.TARGET_FOESIDE) | ((tt == ids.TARGET_ALL) & ~exc)
    t_side = jnp.clip(target, 0, 7) // 4
    hits = (((target >= 0) & (t_side == fs)) | (tt == ids.TARGET_ALL)) & (Q.move_priority(st, dex, u, move) > 0)
    fail = jnp.asarray(on) & jnp.any(hold) & ~skip & hits
    spd = jnp.where(hold, mget(m.speed, refs).astype(I32) * 8 - refs, -(1 << 30))
    holder = refs[jnp.argmax(spd)]
    st = EV.attr_last_move(st, fail, EV.F_STILL)
    st = EV.emit(st, fail, EV.EV_CANT, actor=holder, move=ids.ABILITY_BASE + mget(m.ability, holder) - 1)
    return st, fail


# ------------------------------------------------------------------ Shadow Tag (runEvent('TrapPokemon'))
def shadow_tagged(st, dex, r):
    """Shadow Tag onFoeTrapPokemon: an active foe (adjacent in doubles) holds Shadow Tag and `r` does not; tryTrap(true)
    succeeds unless runTrappingImmunity fails (Ghost)."""
    if aid("shadowtag") <= 0:
        return jnp.zeros((), bool)
    m = st.mons
    rr = jnp.clip(r, 0, 7)
    fs = 1 - rr // 4
    act = st.sides.active[fs].astype(I32)
    refs = fs * 4 + jnp.maximum(act, 0)
    tag = jnp.any((act >= 0) & ~mget(m.fainted, refs) & (mget(m.ability, refs) == aid("shadowtag")))
    return tag & (mget(m.ability, rr) != aid("shadowtag")) & ~CO.trapping_immune(st, rr)


# ------------------------------------------------------------------ Emergency Exit (runEvent('EmergencyExit'))
def emergency_exit(st, ref, original_hp, on):
    """Emergency Exit onEmergencyExit (Champions): hp > 0, hp <= maxhp / 2 < originalHp, canSwitch, no forceSwitchFlag /
    switchFlag -> switchFlag = true, '-activate' X 'ability: Emergency Exit' (the switch request follows at the end of
    the action). Returns st."""
    from vgcjax.battle import faint as F
    from vgcjax.battle.util import mset
    if aid("emergencyexit") <= 0:
        return st
    r = jnp.clip(jnp.asarray(ref, I32), 0, 7)
    m = st.mons
    hp, mx = mget(m.hp, r).astype(I32), mget(m.maxhp, r).astype(I32)
    oh = jnp.asarray(original_hp, I32)
    go = jnp.asarray(on) & (jnp.asarray(ref) >= 0) & _is(mget(m.ability, r), "emergencyexit") & (hp > 0) & \
        (2 * hp <= mx) & (2 * oh > mx) & (F.can_switch(st, r // 4) > 0) & ~mget(m.force_switch_flag, r) & \
        (mget(m.switch_flag, r) == 0)
    st = st.replace(mons=m.replace(switch_flag=mset(m.switch_flag, r, 1, go)))
    return EV.emit(st, go, EV.EV_ACTIVATE, actor=r, move=aeff("emergencyexit"))
