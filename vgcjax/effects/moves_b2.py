"""Move batch B2 (data/moves.ts; Champions overrides in data/mods/champions/moves.ts where noted): Perish Song.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from vgcjax.battle import common as C
from vgcjax.battle import events as EV
from vgcjax.battle import results as RS
from vgcjax.battle.util import mget
from vgcjax.data import ids
from vgcjax.effects import conditions as CO
from vgcjax.effects.hooks import handler
from vgcjax.effects.modifiers import mod

I16, I32 = jnp.int16, jnp.int32


def mid(name):
    return getattr(ids, f"MOVE_{name.upper()}", -999)


def has(name):
    return name in ids.CONDITIONS


# ------------------------------------------------------------------ Perish Song
# '-start' X 'perishN': START with move = perishsong and v2 = N (harness/events.py prints 'perishN')
if mid("perishsong") > 0 and has("perishsong"):
    @handler(ids.HOOK_HITFIELD, int(C.eff_move(mid("perishsong"))), ps="data/moves.ts perishsong.onHitField")
    def perishsong_hit_field(hc, st, dex, rng):
        """Each active (getAllActive order): runEvent('Invulnerability') false (Phantom Force) -> '-miss' source X,
        counted; runEvent('TryHit') null (Soundproof, Good as Gold: '-immune') -> counted; else no perishsong ->
        addVolatile, '-start' X 'perish3' '[silent]'. Nothing counted -> false; a volatile added -> '-fieldactivate'
        'move: Perish Song'."""
        from vgcjax.effects import ability_reactions as AR
        from vgcjax.effects import locked as LK
        u = hc.source
        move = jnp.int32(mid("perishsong"))
        c = CO.cid("perishsong")
        def body(k, carry):                         # each active in getAllActive order (one traced copy)
            st, rng, result, message = carry
            b = st.sides.active[k // 2, k % 2].astype(I32)
            r = (k // 2) * 4 + jnp.maximum(b, 0)
            live = (b >= 0) & ~mget(st.mons.fainted, r)
            inv = live & LK.semi_invulnerable(st, dex, u, r[None], move)[0]
            st = EV.emit(st, inv, EV.EV_MISS, actor=u, target=r)
            live = live & ~inv
            th = (jnp.full(1, RS.BOOL, I32), jnp.ones(1, I32))
            th, st, rng, _ = AR.try_hit(st, dex, rng, r[None], live[None], th, u, move, dex.move_type[move].astype(I32))
            blocked = live & (th[0][0] == RS.NULL)
            add = live & ~blocked & ~CO.has_volatile(st, r, c)
            st, rng, _ = CO.add_volatile(st, dex, rng, r, c, add, source=u, source_effect=C.eff_move(move))
            st = EV.emit(st, add, EV.EV_START, actor=r, move=CO.eff("perishsong"), v1=-1, v2=3)
            return st, rng, result | inv | blocked | add, message | add
        z = jnp.zeros((), bool)
        st, rng, result, message = jax.lax.fori_loop(0, 4, body, (st, rng, z, z))
        st = EV.emit(st, message, EV.EV_FIELDACTIVATE, move=C.eff_move(move))
        return hc.ret(RS.R(RS.BOOL, 0), ~result), st, rng

    @handler(ids.HOOK_RESIDUAL, CO.eff("perishsong"), ps="data/moves.ts perishsong.condition.onResidual")
    def perishsong_residual(hc, st, dex, rng):
        """onResidualOrder 24: '-start' pokemon 'perish<duration>'."""
        r = hc.target
        n = CO.vol_state(st, r, CO.cid("perishsong"))[0].astype(I32)
        return hc, EV.emit(st, True, EV.EV_START, actor=r, move=CO.eff("perishsong"), v1=-1, v2=n), rng

    @handler(ids.HOOK_END, CO.eff("perishsong"), ps="data/moves.ts perishsong.condition.onEnd")
    def perishsong_end(hc, st, dex, rng):
        """'-start' target 'perish0'; target.faint()."""
        from vgcjax.battle import faint as F
        r = hc.target
        st = EV.emit(st, True, EV.EV_START, actor=r, move=CO.eff("perishsong"), v1=-1, v2=0)
        return hc, F.faint(st, r, True), rng


# ------------------------------------------------------------------ Yawn
YAWN_SRC = 1                                 # raw yawn state slot: effectState.source (dropped by the projection)
if mid("yawn") > 0 and has("yawn"):
    @handler(ids.HOOK_TRYHIT, int(C.eff_move(mid("yawn"))), ps="data/moves.ts yawn.onTryHit")
    def yawn_try_hit(hc, st, dex, rng):
        """target.status or !target.runStatusImmunity('slp') (no Reg M-C slp immunity) -> false."""
        fail = mget(st.mons.status, hc.target) > 0
        return hc.ret(RS.R(RS.BOOL, 0), fail), st, rng

    @handler(ids.HOOK_START, CO.eff("yawn"), ps="data/moves.ts yawn.condition.onStart")
    def yawn_start(hc, st, dex, rng):
        """'-start' target 'move: Yawn' '[of] source'."""
        r, c = hc.target, CO.cid("yawn")
        s = CO.vol_state(st, r, c)
        st = CO.set_vol_state(st, r, c, s.at[YAWN_SRC].set(jnp.asarray(hc.source, I16)), True)
        return hc, EV.emit(st, True, EV.EV_START, actor=r, move=CO.eff("yawn"), v1=-1), rng

    @handler(ids.HOOK_END, CO.eff("yawn"), ps="data/moves.ts yawn.condition.onEnd")
    def yawn_end(hc, st, dex, rng):
        """'-end' target 'move: Yawn' '[silent]'; target.trySetStatus('slp', effectState.source) (sourceEffect: the
        yawn condition -> a plain '-status' X 'slp'; Electric / Misty Terrain and Sweet Veil block it)."""
        from vgcjax.effects import statuses as STS
        r = hc.target
        src = CO.vol_state(st, r, CO.cid("yawn"))[YAWN_SRC].astype(I32)
        st = EV.emit(st, True, EV.EV_END, actor=r, move=CO.eff("yawn"), v1=-1)
        st, rng, _, msgs = STS.try_set_status_v(st, dex, rng, jnp.asarray(r, I32)[None], ids.COND_SLP, True, src,
                                                CO.eff("yawn"), 0)
        from vgcjax.effects import berries as BE
        st = STS.emit_status_msgs(st, msgs, 0, r)
        st, rng = BE.after_set_status(st, dex, rng, msgs, 0, r)
        return hc, st, rng


# ------------------------------------------------------------------ Clangorous Soul (Champions: accuracy true)
if mid("clangoroussoul") > 0:
    _cs = int(C.eff_move(mid("clangoroussoul")))

    @handler(ids.HOOK_TRY, _cs, ps="data/moves.ts clangoroussoul.onTry")
    def clangoroussoul_try(hc, st, dex, rng):
        """source.hp <= source.maxhp * 33 / 100 (100 hp <= 33 maxhp) or maxhp 1 -> false."""
        m = st.mons
        u = hc.target
        hp, mx = mget(m.hp, u).astype(I32), mget(m.maxhp, u).astype(I32)
        fail = (100 * hp <= 33 * mx) | (mx == 1)
        return hc.ret(RS.R(RS.BOOL, 0), fail), st, rng

    @handler(ids.HOOK_TRYHIT, _cs, ps="data/moves.ts clangoroussoul.onTryHit")
    def clangoroussoul_try_hit(hc, st, dex, rng):
        """boost(move.boosts) on the user (+1 Atk / Def / SpA / SpD / Spe); no change -> null; else delete
        move.boosts (moveHit applies none: battle/move_pipeline.py)."""
        from vgcjax.battle import move_pipeline as MP
        mv = mid("clangoroussoul")
        st, r = MP.boost(st, hc.target, dex.move_boosts[mv].astype(I32), True, primary=True,
                         source=hc.source, effect=_cs, simple=True)              # +1 only
        return hc.ret(RS.R(RS.NULL), ~RS.truthy(r)), st, rng

    @handler(ids.HOOK_HIT, _cs, ps="data/moves.ts clangoroussoul.onHit")
    def clangoroussoul_hit(hc, st, dex, rng):
        """directDamage(pokemon.maxhp * 33 / 100): max(floor, 1); '-damage' pokemon (no [from])."""
        from vgcjax.battle import faint as F
        u = hc.target
        d = jnp.maximum(mget(st.mons.maxhp, u).astype(I32) * 33 // 100, 1)
        on = mget(st.mons.hp, u) > 0
        st, _ = F.damage(st, u, d, on)
        return hc, EV.emit_hp(st, on, EV.EV_DAMAGE, u), rng


# ------------------------------------------------------------------ Roost
# onType (priority -1) filters Flying out of getTypes() while the volatile lasts (an empty result is Normal); the
# engine keeps pokemon.types as getTypes() would return it: rewritten at Start, restored from the species at End
# (switching out resets types via setSpecies anyway). effectState.typeWas is not modelled (the volatile never
# survives to a decision point except a mid-turn switch request).
if mid("roost") > 0 and has("roost"):
    @handler(ids.HOOK_START, CO.eff("roost"), ps="data/moves.ts roost.condition.onStart")
    def roost_start(hc, st, dex, rng):
        """'-singleturn' target 'move: Roost' (Terastallized: not in Reg M-C); types without Flying."""
        from vgcjax.battle.util import mset
        r = hc.target
        m = st.mons
        t = mget(m.types, r).astype(I32)
        fly = t == ids.TYPE_FLYING
        kept = jnp.where(fly[0], jnp.stack([t[1], 0]), jnp.where(fly[1], jnp.stack([t[0], 0]), t))
        kept = jnp.where(kept[0] == 0, jnp.stack([jnp.int32(ids.TYPE_NORMAL), 0]), kept)
        st = st.replace(mons=m.replace(types=mset(m.types, r, kept.astype(m.types.dtype), jnp.any(fly))))
        return hc, EV.emit(st, True, EV.EV_SINGLETURN, actor=r, move=CO.eff("roost")), rng

    def _roost_filter(t):
        fly = t == ids.TYPE_FLYING
        kept = jnp.where(fly[0], jnp.stack([t[1], 0]), jnp.where(fly[1], jnp.stack([t[0], 0]), t))
        return jnp.where(kept[0] == 0, jnp.stack([jnp.int32(ids.TYPE_NORMAL), 0]), kept)

    @handler(ids.HOOK_END, CO.eff("roost"), ps="data/moves.ts:15449-15453 roost.condition.onType ends")
    def roost_end(hc, st, dex, rng):
        """onType stops filtering: the species' types again, unless a setType (Soak, Protean, ...) replaced the types
        while roosting (or before: then Start changed nothing) -- the current types are then the real ones (PS keeps
        pokemon.types and filters them dynamically)."""
        from vgcjax.battle.util import mset
        r = hc.target
        m = st.mons
        sp = mget(m.species, r).astype(I32)
        spt = dex.species_types[sp].astype(I32)
        cur = mget(m.types, r).astype(I32)
        untouched = jnp.all(cur == _roost_filter(spt)) & jnp.any(spt == ids.TYPE_FLYING)
        return hc, st.replace(mons=m.replace(types=mset(m.types, r, spt.astype(m.types.dtype), untouched))), rng


# ------------------------------------------------------------------ Encore (Champions: changeAction, no OverrideAction)
if mid("encore") > 0 and has("encore"):
    CO.fields("encore", ("move", "move"))

    def _encore_slot(st, r, move):
        mids = mget(st.mons.move_ids, r).astype(I32)
        hit = (mids == move) & (move > 0)
        slot = jnp.argmax(hit).astype(I32)
        return jnp.any(hit), slot

    @handler(ids.HOOK_START, CO.eff("encore"), ps="data/mods/champions/moves.ts encore.condition.onStart")
    def encore_start(hc, st, dex, rng):
        """target.lastMove (none, flags.failencore, no move slot or 0 PP -> false); effectState.move; '-start' target
        'Encore'; queue.willMove(target): none -> duration++; a different move and no Mental Herb held ->
        queue.changeAction(target, {choice: 'move', moveid}): cancelAction, then insertChoice -> resolveAction (no
        targetLoc: getRandomTarget, RANDOM_TARGET phase 0; priority, fractional priority, speed)."""
        from vgcjax.battle import common as C_
        from vgcjax.battle import move_pipeline as MP
        from vgcjax.battle import queue as Q
        from vgcjax.battle import state as S
        from vgcjax.effects import disables as DS
        r, c = hc.target, CO.cid("encore")
        m = st.mons
        move = mget(m.last_move, r).astype(I32)
        known, slot = _encore_slot(st, r, move)
        pp = mget(m.pp, r)[slot]
        w, b = ids.MF_FAILENCORE
        fe = ((dex.move_flags[move, w] >> b) & 1) == 1
        ok = (move > 0) & known & (pp > 0) & ~fe
        st = CO.set_vol_field(st, r, c, CO.slot_of("encore", "move"), move, ok)
        st = EV.emit(st, ok, EV.EV_START, actor=r, move=CO.eff("encore"), v1=-1)
        q = st.queue
        mine = q.valid & (q.kind == S.Q_MOVE) & (Q.entry_ref(q) == r) & ~mget(m.fainted, r)
        will = DS.will_move(st, r) & ~mget(m.fainted, r)
        from vgcjax.effects import locked as LK
        cur = jnp.max(jnp.where(mine, jnp.where(q.move_slot == LK.RECHARGE_SLOT, -1, q.move_id.astype(I32)), 0))
        s = CO.vol_state(st, r, c)
        st = CO.set_vol_state(st, r, c, s.at[0].set(s[0] + 1), ok & ~will)
        from vgcjax.effects import items as IT_
        change = ok & will & (cur != move) & ~IT_.holds(st, r, "mentalherb")    # [C] moves.ts:329
        st = Q.cancel_action(st, r, change)
        st = C_.update_speed_one(st, dex, r, change)                 # insertChoice: choice.pokemon.updateSpeed()
        # resolve-time draws carry step_tag COMMIT (contract §3.1: insertChoice / changeAction resolve)
        tag0 = st.scratch.step_tag
        st = st.replace(scratch=st.scratch.replace(step_tag=jnp.asarray(ids.STEP_COMMIT, tag0.dtype)))
        # resolveAction(move) resolves its satellites first (PS sim/battle-queue.ts:205-209, 236-246): a
        # beforeTurnMove (Counter / Mirror Coat, order 5) or priorityChargeMove (Focus Punch, order 107), each with
        # no targetLoc -> getRandomTarget, and its own getActionSpeed; insertChoice splices them in before the move
        from vgcjax.effects import batch7c as B7C
        from vgcjax.effects import batch_utility as BU
        spd0 = C_.action_speed(st, dex, r)
        btm = change & B7C.has_before_turn(move)
        pcc = change & BU.has_priority_charge(move)
        st = Q.add_entry(st, btm, kind=S.Q_BEFORE_TURN_MOVE, side=r // 4, b=r % 4, speed=spd0, move_id=move)
        st = Q.add_entry(st, pcc, kind=S.Q_PRIORITY_CHARGE, side=r // 4, b=r % 4, speed=spd0, move_id=move)
        _, rng = MP.get_random_target(st, dex, rng, r, move, 0, btm | pcc)
        sat = (btm | pcc).astype(I32)
        # the move's own draw is the second same-key draw of the step when a satellite drew (ADR-108 occurrence)
        from vgcjax.effects import batch8a as B8A        # resolveAction: [C] non-Ghost Curse -> target 'self'
        tgt, rng = MP.get_random_target(st, dex, rng, r, move, 3 * sat, change,
                                        tt=B8A.curse_tt(st, r, move, dex.move_target[move]), resolve=True)
        tside = jnp.clip(tgt, 0, 7) // 4
        tloc = jnp.where(tgt < 0, 0, jnp.where(tside == r // 4, -(MP.position(st, tgt) + 1), MP.position(st, tgt) + 1))
        st = C_.mul_tick(st, 2 + sat, change)           # updateSpeed + getActionSpeed per resolved action (ModifySpe)
        st, frac, rng = Q.frac_priority(st, dex, rng, r, move, change)
        prio = 10 * Q.move_priority(st, dex, r, move) + frac
        st = st.replace(scratch=st.scratch.replace(step_tag=tag0))
        st = Q.add_entry(st, change, kind=S.Q_MOVE, side=r // 4, b=r % 4, priority10=prio, frac10=frac,
                         speed=C_.action_speed(st, dex, r), move_slot=slot, move_id=move, target_loc=tloc,
                         original_target=MP.at_loc(st, r, tloc))
        return hc.ret(RS.R(RS.BOOL, 0), ~ok), st, rng

    @handler(ids.HOOK_END, CO.eff("encore"), ps="data/moves.ts encore.condition.onEnd")
    def encore_end(hc, st, dex, rng):
        """'-end' target 'Encore'."""
        return hc, EV.emit(st, True, EV.EV_END, actor=hc.target, move=CO.eff("encore"), v1=-1), rng

    @handler(ids.HOOK_RESIDUAL, CO.eff("encore"), ps="data/moves.ts encore.condition.onResidual")
    def encore_residual(hc, st, dex, rng):
        """onResidualOrder 16: the encored move's slot is gone or has 0 PP -> removeVolatile('encore')."""
        r, c = hc.target, CO.cid("encore")
        move = CO.vol_state(st, r, c)[CO.slot_of("encore", "move")].astype(I32)
        known, slot = _encore_slot(st, r, move)
        gone = ~known | (mget(st.mons.pp, r)[slot] <= 0)
        st, rng, _ = CO.remove_volatile(st, dex, rng, r, c, gone)
        return hc, st, rng


def encore_disable(st, dex, r, dis, on):
    """encore.condition.onDisableMove: the encored move known -> every other move slot disabled."""
    if not (mid("encore") > 0 and has("encore")):
        return dis
    c = CO.cid("encore")
    move = CO.vol_state(st, r, c)[CO.slot_of("encore", "move")].astype(I32)
    mids = mget(st.mons.move_ids, r).astype(I32)
    act = jnp.asarray(on) & CO.has_volatile(st, r, c) & (move > 0) & jnp.any(mids == move)
    return jnp.where(act & (mids != move) & (mids > 0), 1, dis)


# ------------------------------------------------------------------ Imprison
if mid("imprison") > 0 and has("imprison"):
    @handler(ids.HOOK_START, CO.eff("imprison"), ps="data/moves.ts imprison.condition.onStart")
    def imprison_start(hc, st, dex, rng):
        """'-start' target 'move: Imprison'."""
        return hc, EV.emit(st, True, EV.EV_START, actor=hc.target, move=CO.eff("imprison"), v1=-1), rng

    @handler(ids.HOOK_BEFOREMOVE, CO.eff("imprison"), prefix=ids.PFX_FOE,
             ps="data/moves.ts imprison.condition.onFoeBeforeMove")
    def imprison_foe_before_move(hc, st, dex, rng):
        """priority 4: not Struggle and the Imprison user knows the move -> 'cant' attacker 'move: Imprison' move;
        false."""
        move = jnp.maximum(hc.effect - ids.MOVE_BASE + 1, 0)
        src = jnp.clip(hc.holder, 0, 7)
        block = (move != ids.MOVE_STRUGGLE) & jnp.any(mget(st.mons.move_ids, src).astype(I32) == move)
        st = EV.emit(st, block, EV.EV_CANT, actor=hc.target, move=CO.eff("imprison"))
        return hc.ret(RS.R(RS.BOOL, 0), block), st, rng


def imprison_disable(st, r, dis, on):
    """imprison.condition.onFoeDisableMove: each move the Imprison user knows -> disableMove(id, true) ('hidden'; a
    flag already true stays true)."""
    if not (mid("imprison") > 0 and has("imprison")):
        return dis
    m = st.mons
    mids = mget(m.move_ids, r).astype(I32)
    fs = 1 - jnp.clip(r, 0, 7) // 4
    hit = jnp.zeros(4, bool)
    for b in range(2):
        a = st.sides.active[fs, b].astype(I32)
        h = fs * 4 + jnp.maximum(a, 0)
        held = jnp.asarray(on) & (a >= 0) & (mget(m.hp, h) > 0) & CO.has_volatile(st, h, CO.cid("imprison"))
        known = jnp.any(mids[:, None] == mget(m.move_ids, h).astype(I32)[None, :], axis=1)
        hit = hit | (held & known & (mids > 0))
    return jnp.where(hit & (dis == 0), 2, dis)


# ------------------------------------------------------------------ Trick (Sticky Hold onTryImmunity: not in Reg M-C)
def _item_start(st, dex, rng, r, on):
    """setItem's singleEvent('Start', item) (sim/pokemon.ts:1906-1908) for the impl items with onStart: White Herb
    (negative boosts -> useItem), the terrain seeds (matching terrain -> useItem), Air Balloon ('-item'), Metronome
    (addVolatile('metronome')), the choice items (removeVolatile('choicelock')). Returns (st, rng)."""
    from vgcjax.effects import disables as DS
    from vgcjax.effects import items as IT
    st, rng = IT.white_herb(st, dex, rng, r, on)
    st, rng = IT.seed(st, dex, rng, r, on)
    from vgcjax.effects import batch_forme as BF
    st = BF.air_balloon_start(st, r, on)
    from vgcjax.effects import batch7a as B7
    st = B7.metronome_start(st, r, on)                                  # Metronome onStart: addVolatile
    if "choicelock" in ids.CONDITIONS:
        st, rng, _ = CO.remove_volatile(st, dex, rng, r, CO.cid("choicelock"),
                                        jnp.asarray(on) & DS.is_choice(mget(st.mons.item, r)))
    return st, rng


if mid("trick") > 0:
    @handler(ids.HOOK_HIT, int(C.eff_move(mid("trick"))), ps="data/moves.ts trick.onHit")
    def trick_hit(hc, st, dex, rng):
        """yourItem = target.takeItem(source), myItem = source.takeItem() (no item: undefined; a Mega Stone of its
        holder's species: false); either false or neither item -> items put back (itemState stays cleared), false.
        Then each item must pass singleEvent('TakeItem') for its new holder, else the same. Else '-activate' source
        'move: Trick' '[of] target'; each side setItem (new itemState: effectOrder) + '-item' X item '[from] move:
        Trick', or '-enditem' X oldItem '[silent]' '[from] move: Trick' when it receives nothing."""
        from vgcjax.battle.util import mset
        from vgcjax.effects import moves_b1 as MB1
        t, u = jnp.clip(hc.target, 0, 7), jnp.clip(hc.source, 0, 7)
        m = st.mons
        yi, mi = mget(m.item, t).astype(I32), mget(m.item, u).astype(I32)
        y_false = (yi > 0) & ~MB1.takeable(st, yi, t)
        m_false = (mi > 0) & ~MB1.takeable(st, mi, u)
        from vgcjax.effects import abilities as AB   # each takeItem's runEvent('TakeItem'): Unburden first
        st = AB.unburden(st, t, yi > 0)
        st = AB.unburden(st, u, mi > 0)
        m = st.mons
        taken_y = (yi > 0) & ~y_false                # takeItem cleared the item and its state
        taken_m = (mi > 0) & ~m_false
        fail1 = y_false | m_false | ((yi == 0) & (mi == 0))
        fail2 = ~fail1 & (((mi > 0) & ~MB1.takeable(st, mi, t)) | ((yi > 0) & ~MB1.takeable(st, yi, u)))
        ok = ~fail1 & ~fail2
        zs = jnp.zeros_like(mget(m.item_state, t))
        # takeItem: itemState cleared (effectOrder 0) for each taken item, kept cleared when put back
        m = m.replace(item_state=mset(mset(m.item_state, t, zs, taken_y), u, zs, taken_m),
                      item_seq=mset(mset(m.item_seq, t, 0, taken_y), u, 0, taken_m))
        st = st.replace(mons=m)
        st = EV.emit(st, ok, EV.EV_ACTIVATE, actor=u, move=C.eff_move(mid("trick")))
        seq = st.meta.effect_seq
        for holder, new, old in ((t, mi, yi), (u, yi, mi)):
            m = st.mons
            gets = ok & (new > 0)
            empties = ok & (new == 0)
            m = m.replace(item=mset(m.item, holder, new.astype(m.item.dtype), ok),
                          item_seq=mset(m.item_seq, holder, seq, gets))
            seq = seq + gets.astype(seq.dtype)
            st = st.replace(mons=m, meta=st.meta.replace(effect_seq=seq))
            st, rng = _item_start(st, dex, rng, holder, gets)        # setItem: singleEvent('Start', item)
            seq = st.meta.effect_seq
            st = EV.emit(st, gets, EV.EV_ITEM, actor=holder, move=ids.ITEM_BASE + new - 1, v1=-1)
            st = EV.emit(st, empties, EV.EV_ENDITEM, actor=holder, move=ids.ITEM_BASE + old - 1)
        st = st.replace(meta=st.meta.replace(effect_seq=seq))
        return hc.ret(RS.R(RS.BOOL, 0), ~ok), st, rng


# ------------------------------------------------------------------ Steel Roller
if mid("steelroller") > 0:
    _sr = int(C.eff_move(mid("steelroller")))

    @handler(ids.HOOK_TRY, _sr, ps="data/moves.ts steelroller.onTry")
    def steelroller_try(hc, st, dex, rng):
        """No terrain -> false."""
        return hc.ret(RS.R(RS.BOOL, 0), st.field.terrain == 0), st, rng

    @handler(ids.HOOK_HIT, _sr, ps="data/moves.ts steelroller.onHit")
    def steelroller_hit(hc, st, dex, rng):
        """field.clearTerrain() (FieldEnd: '-fieldend'; TerrainChange: no Reg M-C handler)."""
        from vgcjax.effects import sideconds as SC
        st, rng = SC.clear_terrain(st, dex, rng, True)
        return hc, st, rng


# ------------------------------------------------------------------ Double Shock (Champions: punch flag)
# the onTryMove / self.onHit type-removal family: Double Shock (data/moves.ts doubleshock) and Burn Up
# (data/moves.ts:2092-2117 burnup, Champions: data/mods/champions/moves.ts:109-112; effects/batch9b.py)
TYPE_DROP = tuple((n, getattr(ids, ty)) for n, ty in (("doubleshock", "TYPE_ELECTRIC"), ("burnup", "TYPE_FIRE"))
                  if mid(n) > 0)


def double_shock_try(st, u, move, on):
    """Double Shock / Burn Up onTryMove: a user without the Electric / Fire type -> '-fail' pokemon 'move: X',
    attrLastMove('[still]'), null. Returns (st, null)."""
    fail = jnp.zeros((), bool)
    for n, ty in TYPE_DROP:
        f = jnp.asarray(on) & (move == mid(n)) & ~jnp.any(mget(st.mons.types, u) == ty)
        st = EV.emit(st, f, EV.EV_FAIL, actor=u, move=C.eff_move(mid(n)), flags=EV.F_FAILSTATUS)
        fail = fail | f
    st = EV.attr_last_move(st, fail, EV.F_STILL)
    return st, fail


def double_shock_self(st, u, move, on):
    """self.onHit (selfDrops -> moveHit(source, source, move.self)): setType(getTypes(true) with Electric (Double
    Shock) / Fire (Burn Up) -> '???'); '-start' pokemon 'typechange' <types> '[from] move: X' (START move/v1 = the
    move, v2 = 1: harness/events.py prints 'typechange')."""
    from vgcjax.battle.util import mset
    for n, ty in TYPE_DROP:
        go = jnp.asarray(on) & (move == mid(n)) & (mget(st.mons.hp, u) > 0)
        m = st.mons
        t = mget(m.types, u)
        new = jnp.where(t == ty, ids.TYPE_TYPELESS, t).astype(t.dtype)
        m = m.replace(types=mset(m.types, u, new, go), added_type=mset(m.added_type, u, 0, go))
        st = st.replace(mons=m)
        e = C.eff_move(mid(n))
        st = EV.emit(st, go, EV.EV_START, actor=u, move=e, v1=e, v2=1)
    return st


# ------------------------------------------------------------------ Glaive Rush
if mid("glaiverush") > 0 and has("glaiverush"):
    from vgcjax.effects.modifiers import mod

    @handler(ids.HOOK_START, CO.eff("glaiverush"), ps="data/moves.ts glaiverush.condition.onStart")
    def glaiverush_start(hc, st, dex, rng):
        """'-singlemove' pokemon 'Glaive Rush' '[silent]'."""
        return hc, EV.emit(st, True, EV.EV_SINGLEMOVE, actor=hc.target, move=CO.eff("glaiverush")), rng

    @handler(ids.HOOK_BEFOREMOVE, CO.eff("glaiverush"), ps="data/moves.ts glaiverush.condition.onBeforeMove")
    def glaiverush_before_move(hc, st, dex, rng):
        """priority 100: removeVolatile('glaiverush')."""
        st, rng, _ = CO.remove_volatile(st, dex, rng, hc.target, CO.cid("glaiverush"), True)
        return hc, st, rng

    @mod("ModifyDamage", CO.eff("glaiverush"), prefix=ids.PFX_SOURCE,
         ps="data/moves.ts glaiverush.condition.onSourceModifyDamage")
    def glaiverush_damage(ctx, h):
        """The holder takes chainModify(2)."""
        return jnp.ones(h.shape, bool), jnp.asarray(8192, I32), None


def glaive_rush_target(st, targets):
    """glaiverush.condition.onAccuracy (the holder is the target): accuracy true."""
    if not (mid("glaiverush") > 0 and has("glaiverush")):
        return jnp.zeros(jnp.shape(targets), bool)
    return CO.has_volatile(st, jnp.clip(targets, 0, 7), CO.cid("glaiverush")) & (jnp.asarray(targets) >= 0)


# ------------------------------------------------------------------ Disable (Champions: BeforeMove spares cantusetwice)
if mid("disable") > 0 and has("disable"):
    CO.fields("disable", ("move", "move"))

    @handler(ids.HOOK_TRYHIT, int(C.eff_move(mid("disable"))), ps="data/moves.ts disable.onTryHit")
    def disable_try_hit(hc, st, dex, rng):
        """target.lastMove null (or Struggle; no Max / Z moves) -> false."""
        lm = mget(st.mons.last_move, hc.target).astype(I32)
        fail = (lm == 0) | (lm == ids.MOVE_STRUGGLE)
        return hc.ret(RS.R(RS.BOOL, 0), fail), st, rng

    @handler(ids.HOOK_START, CO.eff("disable"), ps="data/moves.ts disable.condition.onStart")
    def disable_start(hc, st, dex, rng):
        """queue.willMove(pokemon), or the pokemon is the one moving (Cursed Body: not an external move) ->
        duration--; no lastMove or its slot out of PP -> false; '-start' X 'Disable' move (Cursed Body: '[from]
        ability: Cursed Body' '[of] source'); effectState.move = lastMove."""
        from vgcjax.effects import disables as DS
        r, c = hc.target, CO.cid("disable")
        m = st.mons
        lm = mget(m.last_move, r).astype(I32)
        mids = mget(m.move_ids, r).astype(I32)
        hit = (mids == lm) & (lm > 0)
        out_pp = jnp.any(hit & (mget(m.pp, r) <= 0))
        ok = (lm > 0) & ~out_pp
        dec = DS.will_move(st, r) | (st.exec.in_move & (st.exec.u == r))
        s = CO.vol_state(st, r, c)
        st = CO.set_vol_state(st, r, c, s.at[0].set(s[0] - dec.astype(I16)), ok)
        st = CO.set_vol_field(st, r, c, CO.slot_of("disable", "move"), lm, ok)
        ab = (hc.effect >= ids.ABILITY_BASE) & (hc.effect < ids.ABILITY_BASE + len(ids.ABILITIES) - 1)
        st = EV.emit(st, ok, EV.EV_START, actor=r, move=CO.eff("disable"), v1=jnp.where(ab, hc.effect, -1),
                     flags=jnp.where(ab, EV.F_FROM_ABILITY, 0))
        return hc.ret(RS.R(RS.BOOL, 0), ~ok), st, rng

    @handler(ids.HOOK_END, CO.eff("disable"), ps="data/moves.ts disable.condition.onEnd")
    def disable_end(hc, st, dex, rng):
        """'-end' X 'Disable'."""
        return hc, EV.emit(st, True, EV.EV_END, actor=hc.target, move=CO.eff("disable"), v1=-1), rng

    @handler(ids.HOOK_BEFOREMOVE, CO.eff("disable"), ps="data/mods/champions/moves.ts disable.condition.onBeforeMove")
    def disable_before_move(hc, st, dex, rng):
        """priority 7: the disabled move (not a cantusetwice move) -> 'cant' X 'Disable' move; false."""
        r = hc.target
        move = jnp.maximum(hc.effect - ids.MOVE_BASE + 1, 0)
        w, b = ids.MF_CANTUSETWICE
        ctw = ((dex.move_flags[move, w] >> b) & 1) == 1
        stored = CO.vol_state(st, r, CO.cid("disable"))[CO.slot_of("disable", "move")].astype(I32)
        block = (move == stored) & ~ctw
        st = EV.emit(st, block, EV.EV_CANT, actor=r, move=CO.eff("disable"))
        return hc.ret(RS.R(RS.BOOL, 0), block), st, rng


def disable_disable(st, r, dis, on):
    """disable.condition.onDisableMove: the stored move's slot is disabled."""
    if not (mid("disable") > 0 and has("disable")):
        return dis
    c = CO.cid("disable")
    stored = CO.vol_state(st, r, c)[CO.slot_of("disable", "move")].astype(I32)
    mids = mget(st.mons.move_ids, r).astype(I32)
    return jnp.where(jnp.asarray(on) & CO.has_volatile(st, r, c) & (mids == stored) & (mids > 0), 1, dis)

# ------------------------------------------------------------------ formula / condition moves (batch D1)
if mid("poltergeist") > 0:
    _pg = int(C.eff_move(mid("poltergeist")))

    @handler(ids.HOOK_TRY, _pg, ps="data/moves.ts poltergeist.onTry")
    def poltergeist_try(hc, st, dex, rng):
        """onTry(source, target): !!target.item (singleEvent('Try', move, null, pokemon, target): hc.source)."""
        return hc.ret(RS.R(RS.BOOL, 0), mget(st.mons.item, jnp.clip(hc.source, 0, 7)) == 0), st, rng

    @handler(ids.HOOK_TRYHIT, _pg, ps="data/moves.ts poltergeist.onTryHit")
    def poltergeist_try_hit(hc, st, dex, rng):
        """'-activate' target 'move: Poltergeist' item."""
        return hc, EV.emit(st, True, EV.EV_ACTIVATE, actor=hc.target, move=_pg), rng

if mid("firstimpression") > 0:
    _fi = int(C.eff_move(mid("firstimpression")))

    @handler(ids.HOOK_TRY, _fi, ps="data/moves.ts firstimpression.onTry")
    def firstimpression_try(hc, st, dex, rng):
        """source.activeMoveActions > 1 -> false."""
        return hc.ret(RS.R(RS.BOOL, 0), mget(st.mons.active_move_actions, hc.target) > 1), st, rng

    @handler(ids.HOOK_DISABLEMOVE, _fi, ps="data/mods/champions/moves.ts firstimpression.onDisableMove")
    def firstimpression_disable(hc, st, dex, rng):
        """Champions: pokemon.activeMoveActions -> disableMove('firstimpression')."""
        from vgcjax.battle.util import mset
        r = hc.target
        m = st.mons
        go = mget(m.active_move_actions, r) > 0
        slots = mget(m.move_ids, r).astype(I32) == mid("firstimpression")
        dis = mget(m.move_disabled, r)
        new = jnp.where(slots & (dis != 1) & go, 1, dis)
        return hc, st.replace(mons=m.replace(move_disabled=mset(m.move_disabled, r, new.astype(dis.dtype), True))), rng

if mid("upperhand") > 0:
    @handler(ids.HOOK_TRY, int(C.eff_move(mid("upperhand"))), ps="data/moves.ts upperhand.onTry")
    def upperhand_try(hc, st, dex, rng):
        """The target's queued move action: priority > 0.1 and not Status, else false."""
        from vgcjax.battle import queue as Q
        from vgcjax.battle import state as S
        tgt = hc.source
        q = st.queue
        mine = q.valid & (q.kind == S.Q_MOVE) & (Q.entry_ref(q) == tgt) & ~mget(st.mons.fainted, jnp.clip(tgt, 0, 7))
        mv = jnp.max(jnp.where(mine, q.move_id.astype(I32), 0))
        ok = jnp.any(mine) & (Q.move_priority(st, dex, tgt, mv) > 0) & (dex.move_category[mv] != ids.CAT_STATUS)
        return hc.ret(RS.R(RS.BOOL, 0), ~ok), st, rng


def steel_beam_fail(st, dex, rng, u, move, on):
    """Steel Beam onMoveFail (not multihit): damage(round(maxhp / 2), source, source, Steel Beam) ('-damage' X hp
    '[from] Steel Beam'), then runEvent('EmergencyExit') (PS :589-594). Returns (st, rng)."""
    if mid("steelbeam") < 0:
        return st, rng
    from vgcjax.effects import ability_reactions as AR
    from vgcjax.effects import statuses as STS
    go = jnp.asarray(on) & (move == mid("steelbeam")) & (mget(st.mons.hp, u) > 0)
    hp0 = mget(st.mons.hp, u).astype(I32)
    st, rng = STS.effect_damage(st, dex, rng, u, (mget(st.mons.maxhp, u).astype(I32) + 1) // 2,
                                C.eff_move(mid("steelbeam")), go)
    return AR.emergency_exit(st, u, hp0, go), rng


def _status_of(ctx, r):
    import jax
    return jax.vmap(lambda d: mget(ctx.st.mons.status, jnp.clip(d, 0, 7)).astype(I32))(r)


if mid("lashout") > 0:
    @mod("BasePower", int(C.eff_move(mid("lashout"))), ps="data/moves.ts lashout.onBasePower")
    def lashout_bp(ctx, h):
        """source.statsLoweredThisTurn -> chainModify(2)."""
        import jax
        low = jax.vmap(lambda d: mget(ctx.st.mons.stats_lowered_this_turn, jnp.clip(d, 0, 7)))(ctx.tgt)
        return low & (ctx.src >= 0), jnp.asarray(8192, I32), None

if mid("facade") > 0:
    @mod("BasePower", int(C.eff_move(mid("facade"))), ps="data/moves.ts facade.onBasePower")
    def facade_bp(ctx, h):
        """pokemon.status && status !== 'slp' -> chainModify(2)."""
        s = _status_of(ctx, ctx.tgt)
        return (s > 0) & (s != ids.COND_SLP) & (ctx.src >= 0), jnp.asarray(8192, I32), None

if mid("venoshock") > 0:
    @mod("BasePower", int(C.eff_move(mid("venoshock"))), ps="data/moves.ts venoshock.onBasePower")
    def venoshock_bp(ctx, h):
        """target.status psn / tox -> chainModify(2)."""
        s = _status_of(ctx, ctx.src)
        return ((s == ids.COND_PSN) | (s == ids.COND_TOX)) & (ctx.src >= 0), jnp.asarray(8192, I32), None


# ------------------------------------------------------------------ Healing Wish
if mid("healingwish") > 0 and "healingwish" in ids.CONDITIONS:
    @handler(ids.HOOK_TRYHIT, int(C.eff_move(mid("healingwish"))), ps="data/moves.ts healingwish.onTryHit")
    def healingwish_try_hit(hc, st, dex, rng):
        """!canSwitch(source.side) -> attrLastMove('[still]'), '-fail' source, NOT_FAIL."""
        from vgcjax.battle import faint as F
        u = hc.source
        fail = F.can_switch(st, jnp.clip(u, 0, 7) // 4) <= 0
        st = EV.attr_last_move(st, fail, EV.F_STILL)
        st = EV.emit(st, fail, EV.EV_FAIL, actor=u)
        return hc.ret(RS.R(RS.NOTFAIL, 0), fail), st, rng

    @handler(ids.HOOK_SWITCHIN, CO.eff("healingwish"), ps="data/moves.ts healingwish.condition.onSwitchIn / onSwap")
    def healingwish_switch_in(hc, st, dex, rng):
        """singleEvent('Swap'): not fainted and (hp < maxhp or a status) -> heal(maxhp) (no TryHeal), clearStatus,
        '-heal' X hp '[from] move: Healing Wish', removeSlotCondition."""
        from vgcjax.battle import faint as F
        from vgcjax.battle import move_pipeline as MP
        from vgcjax.effects import sideconds as SC
        from vgcjax.effects import statuses as STS
        r = hc.target
        m = st.mons
        go = ~mget(m.fainted, r) & ((mget(m.hp, r) < mget(m.maxhp, r)) | (mget(m.status, r) > 0))
        st, _ = F.heal(st, r, mget(m.maxhp, r).astype(I32), go)
        st = STS.clear_status(st, r, go)
        st = EV.emit_hp(st, go, EV.EV_HEAL, r, move=C.eff_move(mid("healingwish")), flags=EV.F_FROM)
        st, rng = SC.remove_slot_condition(st, dex, rng, r // 4, jnp.maximum(MP.position(st, r), 0),
                                           CO.cid("healingwish"), go)
        return hc, st, rng


# ------------------------------------------------------------------ Heal Pulse / Strength Sap / Soak / Pollen Puff
if mid("healpulse") > 0:
    @handler(ids.HOOK_HIT, int(C.eff_move(mid("healpulse"))), ps="data/moves.ts healpulse.onHit")
    def healpulse_hit(hc, st, dex, rng):
        """heal(Mega Launcher ? modify(baseMaxhp, 0.75) : ceil(baseMaxhp / 2)) ('-heal' X hp); failed -> '-fail'
        target 'heal', NOT_FAIL; else the heal result."""
        from vgcjax.battle import move_pipeline as MP
        from vgcjax.core import fixedpoint as FP
        from vgcjax.effects.abilities import aid
        t, u = hc.target, hc.source
        mx = mget(st.mons.maxhp, t).astype(I32)
        ml = mget(st.mons.ability, jnp.clip(u, 0, 7)) == aid("megalauncher")
        amt = jnp.where(ml, FP.modify_raw(mx, 3072), (mx + 1) // 2)
        st, r = MP.battle_heal(st, t, amt, True)
        ok = RS.truthy(r)
        st = EV.emit(st, ~ok, EV.EV_FAIL, actor=t, flags=EV.F_HEAL)
        return hc.ret(RS.where(ok, RS.R(RS.BOOL, 1), RS.R(RS.NOTFAIL, 0))), st, rng

if mid("strengthsap") > 0:
    @handler(ids.HOOK_HIT, int(C.eff_move(mid("strengthsap"))), ps="data/moves.ts strengthsap.onHit")
    def strengthsap_hit(hc, st, dex, rng):
        """target at -6 Atk -> false; atk = target.getStat('atk', false, true) (boosted, unmodified);
        boost({atk: -1}, target, source, null, false, isSelf); heal(atk, source, target) ('-heal' source hp);
        !!(heal || boost)."""
        from vgcjax.battle import move_pipeline as MP
        from vgcjax.core import stats as ST
        t, u = hc.target, hc.source
        m = st.mons
        b0 = mget(m.boosts, t)[0].astype(I32)
        floor = b0 == -6
        atk = ST.boosted(mget(m.stats, t)[0].astype(I32), b0)
        st, br = MP.boost(st, t, jnp.zeros(7, I32).at[0].set(-1), ~floor, primary=False, source=u,
                          effect=C.eff_move(mid("strengthsap")))
        st, hr = MP.battle_heal(st, jnp.clip(u, 0, 7), atk, ~floor, big_root=True)   # Big Root (TryHeal)
        ok = RS.truthy(hr) | RS.truthy(br)
        return hc.ret(RS.where(floor, RS.R(RS.BOOL, 0), RS.R(RS.BOOL, ok.astype(I32)))), st, rng

if mid("soak") > 0:
    @handler(ids.HOOK_HIT, int(C.eff_move(mid("soak"))), ps="data/moves.ts soak.onHit")
    def soak_hit(hc, st, dex, rng):
        """Already pure Water -> '-fail' target, null; else setType('Water') (addedType cleared), '-start' target
        'typechange' 'Water' (START move = Soak, v2 = 1: harness/events.py prints 'typechange')."""
        from vgcjax.battle.util import mset
        t = hc.target
        m = st.mons
        ty = mget(m.types, t).astype(I32)
        water = (ty[0] == ids.TYPE_WATER) & (ty[1] <= 0)
        st = EV.emit(st, water, EV.EV_FAIL, actor=t)
        new = jnp.stack([jnp.int32(ids.TYPE_WATER), jnp.int32(-1)]).astype(m.types.dtype)
        m = m.replace(types=mset(m.types, t, new, ~water), added_type=mset(m.added_type, t, 0, ~water))
        st = EV.emit(st.replace(mons=m), ~water, EV.EV_START, actor=t, move=C.eff_move(mid("soak")), v1=-1, v2=1)
        return hc.ret(RS.R(RS.NULL), water), st, rng

if mid("pollenpuff") > 0:
    _pp = int(C.eff_move(mid("pollenpuff")))

    @handler(ids.HOOK_TRYHIT, _pp, ps="data/moves.ts pollenpuff.onTryHit")
    def pollenpuff_try_hit(hc, st, dex, rng):
        """An ally target: move.basePower = 0 (getDamage -> undefined: no damage, no crit / roll), infiltrates."""
        ally = (jnp.clip(hc.target, 0, 7) // 4) == (jnp.clip(hc.source, 0, 7) // 4)
        ex = st.exec
        return hc, st.replace(exec=ex.replace(bp=jnp.where(ally, 0, ex.bp).astype(ex.bp.dtype))), rng

    @handler(ids.HOOK_HIT, _pp, ps="data/moves.ts pollenpuff.onHit")
    def pollenpuff_hit(hc, st, dex, rng):
        """An ally target: heal(floor(baseMaxhp / 2)) ('-heal' X hp); a failed heal -> NOT_FAIL."""
        from vgcjax.battle import move_pipeline as MP
        t, u = hc.target, hc.source
        ally = (jnp.clip(t, 0, 7) // 4) == (jnp.clip(u, 0, 7) // 4)
        from vgcjax.effects import batch_damaging as BD                   # healblock.onTryHeal's Pollen Puff branch
        st = BD.pollenpuff_heal_block_msg(st, t, u, ally)
        st, r = MP.battle_heal(st, t, mget(st.mons.maxhp, t).astype(I32) // 2, ally)
        return hc.ret(RS.R(RS.NOTFAIL, 0), ally & ~RS.truthy(r)), st, rng


# ------------------------------------------------------------------ Substitute (the move)
if mid("substitute") > 0 and "substitute" in ids.CONDITIONS:
    _sb = int(C.eff_move(mid("substitute")))

    @handler(ids.HOOK_TRYHIT, _sb, ps="data/moves.ts substitute.onTryHit")
    def substitute_try_hit(hc, st, dex, rng):
        """A substitute already up -> '-fail' X 'move: Substitute'; hp <= maxhp / 4 or maxhp 1 -> '-fail' X
        'move: Substitute' '[weak]'; both NOT_FAIL."""
        u = hc.target
        m = st.mons
        hp, mx = mget(m.hp, u).astype(I32), mget(m.maxhp, u).astype(I32)
        fail = CO.has_volatile(st, u, CO.cid("substitute")) | (4 * hp <= mx) | (mx == 1)
        st = EV.emit(st, fail, EV.EV_FAIL, actor=u, move=_sb, flags=EV.F_FAILSTATUS)
        return hc.ret(RS.R(RS.NOTFAIL, 0), fail), st, rng

    @handler(ids.HOOK_HIT, _sb, ps="data/moves.ts substitute.onHit")
    def substitute_hit(hc, st, dex, rng):
        """directDamage(maxhp / 4): '-damage' X hp (no [from])."""
        from vgcjax.battle import faint as F
        u = hc.target
        amt = jnp.maximum(mget(st.mons.maxhp, u).astype(I32) // 4, 1)
        st, _ = F.damage(st, u, amt, True)
        return hc, EV.emit_hp(st, True, EV.EV_DAMAGE, u), rng


# ------------------------------------------------------------------ Revival Blessing
if mid("revivalblessing") > 0 and "revivalblessing" in ids.CONDITIONS:
    @handler(ids.HOOK_TRYHIT, int(C.eff_move(mid("revivalblessing"))), ps="data/moves.ts revivalblessing.onTryHit")
    def revivalblessing_try_hit(hc, st, dex, rng):
        """No fainted party member on the user's side -> false."""
        side = jnp.clip(hc.source, 0, 7) // 4
        any_fnt = jnp.any(st.mons.fainted[side])
        return hc.ret(RS.R(RS.BOOL, 0), ~any_fnt), st, rng


def reviving(st, side, slot):
    """side.slotConditions[position]['revivalblessing'] (the request's `reviving`)."""
    if "revivalblessing" not in ids.CONDITIONS:
        return jnp.zeros((), bool)
    k = CO.cid("revivalblessing") - ids.SLOT_BASE
    return ((st.sides.slot_cond_bits[side, slot] >> jnp.uint32(k)) & 1) == 1
