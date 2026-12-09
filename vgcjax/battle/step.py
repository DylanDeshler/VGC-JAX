"""`step` (04 §2): apply both players' choices, then run the turn until the next decision point or the end.

Control structure (ADR-104 option 4): one `fori` of `cfg.micro_steps` micro-steps. A micro-step either selects the
next queued action (light action, residual, or a move: its preludes and first hit) or runs one more hit of the move
in progress (`st.exec`); then the move's tails if its hits are done, the runAction tail, and end of turn once the
queue is drained. A turn that needs more micro-steps continues in the next `step` call with phase CONT (no decision
for either player; actions are ignored).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from vgcjax.battle import common as C
from vgcjax.battle import errors as E
from vgcjax.battle import events as EV
from vgcjax.battle import faint as F
from vgcjax.battle import init as INIT
from vgcjax.battle import move_pipeline as MP
from vgcjax.battle import queue as Q
from vgcjax.battle import requests as REQ
from vgcjax.battle import state as S
from vgcjax.battle import switching as SW
from vgcjax.effects import fieldevent as FE
from vgcjax.effects import registry  # noqa: F401  (handler registration)
from vgcjax.battle.util import mget, mset, or_flag
from vgcjax.core import rng as R
from vgcjax.data import ids

I8, I16, I32 = jnp.int8, jnp.int16, jnp.int32
LIGHT = (S.Q_BEFORE_TURN, S.Q_START, S.Q_SWITCH, S.Q_INSTASWITCH, S.Q_RUN_SWITCH, S.Q_MEGA, S.Q_BEFORE_TURN_MOVE,
         S.Q_PRIORITY_CHARGE, S.Q_REVIVAL)
ACTION_NAME = {S.Q_BEFORE_TURN: "beforeTurn", S.Q_START: "start", S.Q_SWITCH: "switch", S.Q_INSTASWITCH: "instaswitch",
               S.Q_RUN_SWITCH: "runSwitch", S.Q_MEGA: "megaEvo", S.Q_REVIVAL: "revivalblessing", S.Q_RESIDUAL: "residual"}
STEP_TAG = {S.Q_SWITCH: ids.STEP_A_SWITCH, S.Q_INSTASWITCH: ids.STEP_A_SWITCH, S.Q_MEGA: ids.STEP_A_MEGA,
            S.Q_BEFORE_TURN: ids.STEP_A_OTHER, S.Q_BEFORE_TURN_MOVE: ids.STEP_A_OTHER, S.Q_REVIVAL: ids.STEP_A_OTHER,
            S.Q_PRIORITY_CHARGE: ids.STEP_A_OTHER, S.Q_START: ids.STEP_A_OTHER, S.Q_MOVE: ids.STEP_B_MOVE,
            S.Q_RESIDUAL: ids.STEP_RESIDUAL, S.Q_RUN_SWITCH: ids.STEP_SWITCHIN}


def _lookup(table: dict, kind, default):
    out = jnp.asarray(default, I32)
    for k, v in table.items():
        out = jnp.where(kind == k, v, out)
    return out


def entry_step_ctx(st, kind, ref, move_id, is_move):
    """step_tag / step_actor / step_subject / action_ord of a queue entry (contract §3.1)."""
    tag = _lookup(STEP_TAG, kind, ids.STEP_COMMIT)
    subj = _lookup({k: C.eff_action(v) for k, v in ACTION_NAME.items()}, kind, -1)
    subj = jnp.where(move_id > 0, C.eff_move(move_id), subj)
    actor = jnp.where(kind == S.Q_RESIDUAL, -1, ref)
    aord = jnp.where(is_move, mget(st.scratch.move_actions, jnp.clip(ref, 0, 7)), 0)
    return tag, actor, subj, aord


# ------------------------------------------------------------------ commits
def commit_preview(st, dex, a, on):
    """PS: commitChoices for team preview, then runAction('team') x8 and queue [start]."""
    st2 = INIT.apply_preview(st, dex, a)
    st2 = C.mul_tick(st2, 8, True)          # resolveAction getActionSpeed for the 8 'team' actions (4 per side)
    meta = st2.meta
    st2 = st2.replace(meta=meta.replace(mid_turn=jnp.asarray(True), phase=jnp.asarray(S.MOVE, I8)))
    from vgcjax.battle.util import tree_where
    return tree_where(on, st2, st)


def decode_move_slot(st, dex, side, slot, a):
    """Engine slot action -> (is_move, is_switch, move_slot, move_id, target_loc, mega, switch_b). 04 §4.3."""
    a = jnp.asarray(a, I32)
    b = st.sides.active[side, slot].astype(I32)
    u = side * 4 + jnp.maximum(b, 0)
    m = st.mons
    struggle, shown = REQ.struggle_state(st, u)
    mi = a // 6
    t = (a % 6) // 2
    mega = (a % 2) == 1
    # a locked Pokemon's single option is its locked move at the locked target (sim/side.ts:675-690)
    from vgcjax.effects import locked as LK
    lk, lk_rc, lk_move, lk_loc = LK.locked(st, u)
    # a Recharge action keeps move_slot -2 (its PS moveid is 'recharge', not the queued recharge move)
    lk_slot = jnp.where(lk_rc, LK.RECHARGE_SLOT, jnp.argmax(mget(m.move_ids, u) == lk_move).astype(I32))
    struggle = struggle & ~lk
    move_id = jnp.where(lk, lk_move, jnp.where(struggle, ids.MOVE_STRUGGLE, mget(m.move_ids, u)[jnp.clip(mi, 0, 3)]))
    move_slot = jnp.where(lk, lk_slot, jnp.where(struggle, -1, mi))
    from vgcjax.effects import batch8a as B8A                 # Curse: request target 'self' for a non-Ghost user
    tt = B8A.curse_tt(st, u, move_id, dex.move_target[move_id])
    choosable = REQ.choosable(tt)
    ally_loc = -(2 - slot)
    self_loc = -(slot + 1)
    loc = jnp.where(tt == ids.TARGET_ADJACENTALLYORSELF, jnp.where(t == 0, self_loc, ally_loc),
                    jnp.where(t == 0, 1, jnp.where(t == 1, 2, ally_loc)))
    loc = jnp.where(lk, lk_loc, jnp.where(choosable & ~struggle, loc, 0))
    return (a < 24), (a >= 24) & (a < 28), move_slot, move_id, loc, mega & (~struggle | shown) & ~lk, a - 24


def resolve_loc(st, dex, u, move_id, loc, rng=None, on=True, ord_=0):
    """PS resolveAction (sim/battle-queue.ts:268-272): an action without a target location gets
    getLocOf(getRandomTarget()). Self-type targets -> own location; adjacentAlly -> the ally if alive; everything else
    -> a random living foe: a don't-care draw (contract §6) the engine consumes quietly when PS's value is forced
    (ADR-108: it becomes lastMoveTargetLoc), else the first living foe. Returns loc, or (loc, rng) when rng is given."""
    from vgcjax.effects import batch8a as B8A                 # Curse: resolveAction target 'self' (non-Ghost)
    tt = B8A.curse_tt(st, u, move_id, dex.move_target[move_id])
    pos = MP.position(st, u)
    self_loc = -(pos + 1)
    selfish = ((tt == ids.TARGET_SELF) | (tt == ids.TARGET_ALL) | (tt == ids.TARGET_ALLYSIDE) |
               (tt == ids.TARGET_ALLYTEAM) | (tt == ids.TARGET_ADJACENTALLYORSELF))
    ally = MP.living_ally(st, u)
    foes, fok = MP.living_foes(st, u)
    foe_loc = jnp.where(fok[0], 1, jnp.where(fok[1], 2, 1))
    from vgcjax.effects import batch_md as BMD      # [C] scripts.ts:133: foes.filter(!volatiles['commanding'])
    fok = fok & ~BMD.is_commanding(st, foes)
    foe_loc = jnp.where(fok[0], 1, jnp.where(fok[1], 2, foe_loc))
    if rng is not None:
        need = jnp.asarray(on) & (loc == 0) & ~selfish & (tt != ids.TARGET_ADJACENTALLY)
        key = C.dkey(st, ids.DK_RANDOM_TARGET, actor=u, subject=C.eff_move(move_id), ord=ord_)
        pick, rng = R.sample_ref(rng, key, foes, fok, active=need, quiet=True)
        foe_loc = jnp.where(jnp.any(fok), MP.position(st, jnp.clip(pick, 0, 7)) + 1, foe_loc)
    new = jnp.where(selfish, self_loc, jnp.where(tt == ids.TARGET_ADJACENTALLY,
                                                 jnp.where(ally >= 0, -(2 - pos), 0), foe_loc))
    out = jnp.where(loc == 0, new, loc)
    return out if rng is None else (out, rng)


def commit_move(st, dex, rng, actions, on):
    """PS: commitChoices for a MOVE request (04 §5.2): updateSpeed, resolve each slot action, then (fresh turn)
    beforeTurn + residual. Returns (st, rng)."""
    on = jnp.asarray(on)
    st = C.update_speed(st, dex, on)
    st = C.set_step(st, ids.STEP_COMMIT, -1, -1, 0, on)
    for side in range(2):
        for slot in range(2):
            a = actions[side][slot]
            b = st.sides.active[side, slot].astype(I32)
            u = side * 4 + jnp.maximum(b, 0)
            is_move, is_switch, mslot, mid, loc, mega, sb = decode_move_slot(st, dex, side, slot, a)
            occ = on & (b >= 0)
            spd = C.action_speed(st, dex, u)
            # megaEvo satellite (order 104), priorityChargeMove (order 107, PS sim/battle-queue.ts:236-242: Chilly
            # Reception, effects/batch_utility.py), then the move (order 200); each resolved action's getActionSpeed
            from vgcjax.effects import batch_utility as BU
            pcc = occ & is_move & BU.has_priority_charge(mid)
            # beforeTurnMove (order 5, PS sim/battle-queue.ts:205-209): Counter / Mirror Coat (effects/batch7c.py)
            from vgcjax.effects import batch7c as B7
            btm = occ & is_move & B7.has_before_turn(mid)
            st = Q.add_entry(st, occ & is_move & mega, kind=S.Q_MEGA, side=side, b=b, speed=spd)
            st = Q.add_entry(st, pcc, kind=S.Q_PRIORITY_CHARGE, side=side, b=b, speed=spd, move_id=mid)
            # resolveAction({choice: 'priorityChargeMove', move}) has no targetLoc -> getRandomTarget (PS
            # sim/battle-queue.ts:236-242 -> :266-271): a RANDOM_TARGET draw for a single-target move (Focus Punch;
            # Chilly Reception's 'all' target returns the user, no draw). The result is unused.
            _, rng = MP.get_random_target(st, dex, rng, u, mid, 0, pcc)
            st = Q.add_entry(st, btm, kind=S.Q_BEFORE_TURN_MOVE, side=side, b=b, speed=spd, move_id=mid)
            st = C.mul_tick(st, (occ & is_move & mega).astype(I32) + (occ & (is_move | is_switch)).astype(I32) +
                            pcc.astype(I32) + btm.astype(I32))
            # the beforeTurnMove satellite is resolved first with the action's (missing) targetLoc: its own nominal
            # getRandomTarget (ord 0); the move's draw is then the second same-key draw (ADR-108: ord 3)
            _, rng = resolve_loc(st, dex, u, mid, loc, rng, btm)
            sat_drew = pcc | (btm & (loc == 0))
            loc, rng = resolve_loc(st, dex, u, mid, loc, rng, occ & is_move, ord_=jnp.where(sat_drew, 3, 0))
            st, frac, rng = Q.frac_priority(st, dex, rng, u, mid, occ & is_move)
            prio = 10 * Q.move_priority(st, dex, u, mid) + frac
            orig = MP.at_loc(st, u, loc)
            st = Q.add_entry(st, occ & is_move, kind=S.Q_MOVE, side=side, b=b, priority10=prio, frac10=frac, speed=spd,
                             move_slot=mslot, move_id=mid, target_loc=loc, original_target=orig)
            st = Q.add_entry(st, occ & is_switch, kind=S.Q_SWITCH, side=side, b=b, speed=spd, switch_target_b=sb)
    fresh = on & ~st.meta.mid_turn
    st = Q.add_entry(st, fresh, kind=S.Q_BEFORE_TURN, speed=1)
    st = Q.add_entry(st, fresh, kind=S.Q_RESIDUAL, speed=1)
    meta = st.meta
    return st.replace(meta=meta.replace(mid_turn=meta.mid_turn | on)), rng


def commit_switch(st, dex, actions, on):
    """PS: commitChoices for a SWITCH request (04 §10.3): instaswitch entries (prepend) before the remainder."""
    on = jnp.asarray(on)
    st = C.update_speed(st, dex, on)
    st = C.set_step(st, ids.STEP_COMMIT, -1, -1, 0, on)
    for side in range(2):
        for slot in range(2):
            a = jnp.asarray(actions[side][slot], I32)
            b = st.sides.active[side, slot].astype(I32)
            u = side * 4 + jnp.maximum(b, 0)
            m = st.mons
            flag = mget(m.switch_flag, u)
            go = on & (b >= 0) & (flag != 0) & (a >= 24) & (a < 28)
            src = jnp.where(flag >= 2, flag - 2, 0)
            from vgcjax.effects import moves_b2 as MB2
            rv = MB2.reviving(st, side, slot)                 # side.ts:965-976: choice 'revivalblessing'
            st = Q.add_entry(st, go & ~rv, kind=S.Q_INSTASWITCH, side=side, b=b, speed=C.action_speed(st, dex, u),
                             switch_target_b=a - 24, source_effect=src, prepend=True)
            st = Q.add_entry(st, go & rv, kind=S.Q_REVIVAL, side=side, b=b, speed=C.action_speed(st, dex, u),
                             switch_target_b=a - 24)
            st = C.mul_tick(st, 1, go)
            m = st.mons
            st = st.replace(mons=m.replace(switch_flag=mset(m.switch_flag, u, 0, go)))
    return st


# ------------------------------------------------------------------ actions
def _flagged(st, cursor, on):
    """forceSwitchFlag on active positions >= cursor (p1a p1b p2a p2b = 0..3). Returns (bool[4], refs[4])."""
    act = st.sides.active.reshape(4).astype(I32)
    refs = (jnp.arange(4) // 2) * 4 + jnp.maximum(act, 0)
    fl = jnp.asarray(on) & (act >= 0) & mget(st.mons.force_switch_flag, refs) & (jnp.arange(4) >= cursor)
    return fl, refs


def run_light(st, dex, rng, cfg, idx, on, tail=False):
    """Execute a light (non-move) queue entry (PS: sim/battle.ts:2718-2859 runAction per choice), or, for `tail`, the
    next forced switch of a pending runAction tail (PS :2867-2875: dragIn for the first flagged position from the
    cursor). Every switch-in and runSwitch of a micro-step goes through the single sites below (ADR-107 §3.2)."""
    q = st.queue
    kind = q.kind[idx]
    side = q.side[idx].astype(I32)
    b = q.actor_b[idx].astype(I32)
    ref = jnp.where(b >= 0, side * 4 + b, -1)
    on = jnp.asarray(on)
    tail = jnp.asarray(tail)
    # start runs once, outside the action loops (run_start)
    # forced switch of a pending tail: FORCED_SWITCH_PICK, then switchIn(isDrag) with an inline runSwitch
    sc = st.scratch
    fl, frefs = _flagged(st, sc.tail_pos.astype(I32), tail)
    di = jnp.argmax(fl)
    dgo = jnp.any(fl)
    d_side, d_pos = di // 2, di % 2
    d_b, d_ok, rng = SW.drag_pick(st, rng, d_side, d_pos, dgo & (mget(st.mons.hp, frefs[di]) > 0))
    m = st.mons
    st = st.replace(mons=m.replace(force_switch_flag=mset(m.force_switch_flag, frefs[di], False, dgo)),
                    scratch=sc.replace(tail_pos=jnp.where(dgo, di + 1, sc.tail_pos).astype(I8)))
    # switch / instaswitch (PS :2814-2820): switchIn(target, pokemon.position, sourceEffect)
    is_sw = on & ((kind == S.Q_SWITCH) | (kind == S.Q_INSTASWITCH))
    pos = MP.position(st, ref)
    st, rng = SW.switch_in(st, dex, rng, jnp.where(d_ok, d_side, side), jnp.where(d_ok, d_pos, jnp.maximum(pos, 0)),
                           jnp.where(d_ok, d_b, q.switch_target_b[idx]), (is_sw & (pos >= 0)) | d_ok,
                           source_effect=jnp.where(d_ok, 0, q.source_effect[idx]), is_drag=d_ok)
    # runSwitch (batched): a queued runSwitch entry, or a drag's inline runSwitch (also drains queued ones)
    st, rng = SW.run_switch(st, dex, rng, [jnp.where(d_ok, d_side * 4 + d_b, ref)],
                            (on & (kind == S.Q_RUN_SWITCH)) | d_ok)
    # beforeTurn: eachEvent('BeforeTurn') (hooks M3); megaEvo (M3.6); others unsupported in core
    # megaEvo (PS :2766-2768): runMegaEvo
    from vgcjax.effects import mega as MG
    st, rng = MG.mega_evolve(st, dex, rng, ref, on & (kind == S.Q_MEGA))
    st, rng = revive(st, dex, rng, side, b, q.switch_target_b[idx].astype(I32), on & (kind == S.Q_REVIVAL))
    # priorityChargeMove (PS :2792-2797): move.priorityChargeCallback(pokemon) (effects/batch_utility.py)
    from vgcjax.effects import batch_utility as BU
    pc = on & (kind == S.Q_PRIORITY_CHARGE)
    # beforeTurnMove (PS :2783-2791): move.beforeTurnCallback (Counter / Mirror Coat, effects/batch7c.py); both
    # actions' callbacks are one addVolatile (the move picks the condition)
    from vgcjax.effects import batch7c as B7
    btm = on & (kind == S.Q_BEFORE_TURN_MOVE)
    st, rng = BU.priority_charge(st, dex, rng, ref, q.move_id[idx], pc | btm)
    unsupported = on & ((btm & ~B7.has_before_turn(q.move_id[idx])) | (pc & ~BU.has_priority_charge(q.move_id[idx])))
    st = or_flag(st, E.ERR_UNSUPPORTED_EFFECT, unsupported)
    return st, rng


def revive(st, dex, rng, side, b, tb, on):
    """PS: sim/battle.ts:2821-2838 the 'revivalblessing' action: pokemonLeft++; the target still in an active
    position -> an instaswitch of it into that position; fainted / faintQueued false, status '', hp =
    trunc(maxhp / 2), '-heal' X hp '[from] move: Revival Blessing'; removeSlotCondition(user, 'revivalblessing')."""
    from vgcjax.effects import conditions as CO
    from vgcjax.effects import sideconds as SC
    on = jnp.asarray(on)
    t = side * 4 + jnp.clip(tb, 0, 3)
    sd = st.sides
    st = st.replace(sides=sd.replace(pokemon_left=sd.pokemon_left.at[side].add(on.astype(sd.pokemon_left.dtype))))
    act = st.sides.active[side].astype(I32)
    in_slot = on & jnp.any(act == tb)
    st = Q.add_entry(st, in_slot, kind=S.Q_INSTASWITCH, side=side, b=tb, speed=C.action_speed(st, dex, t),
                     switch_target_b=tb, prepend=True)
    m = st.mons
    st = st.replace(mons=m.replace(fainted=mset(m.fainted, t, False, on), faint_queued=mset(m.faint_queued, t, False, on),
                                   hp=mset(m.hp, t, jnp.maximum(mget(m.maxhp, t).astype(I32) // 2, 1), on)))
    m = st.mons
    st = st.replace(mons=m.replace(status=mset(m.status, t, 0, on),
                                   status_state=mset(m.status_state, t, jnp.zeros_like(mget(m.status_state, t)), on)))
    st = EV.emit_hp(st, on, EV.EV_HEAL, t, move=C.eff_move(ids.MOVE_REVIVALBLESSING), flags=EV.F_FROM)
    pos = jnp.argmax(act == b)
    st, rng = SC.remove_slot_condition(st, dex, rng, side, pos, CO.cid("revivalblessing"), on)
    return st, rng


def run_start(st, dex, rng, on):
    """The `start` action queued by team preview (PS: sim/battle.ts:2723-2756: leads switch in, p1a p1b p2a p2b),
    run directly after the preview commit instead of inside the action loops (it is the queue's only entry then),
    followed by its runAction tail. Returns (st, rng)."""
    on = jnp.asarray(on)
    st = C.set_step(st, STEP_TAG[S.Q_START], -1, C.eff_action("start"), 0, on)
    sides = st.sides
    st = st.replace(sides=sides.replace(pokemon_left=jnp.where(on & (sides.pokemon_left > 0), 4,
                                                               sides.pokemon_left).astype(I8)))

    def lead(i, c):
        st, rng = c
        return SW.switch_in(st, dex, rng, i // 2, i % 2, i % 2, on)
    st, rng = jax.lax.fori_loop(0, 4, lead, (st, rng))
    return post_action(st, dex, rng, S.Q_START, on)


def post_action(st, dex, rng, kind, on, cursor=0, residual_hp=None, switch_hp=None):
    """PS runAction tail (sim/battle.ts:2861-2986; 04 §7.9). Returns (st, rng).

    (a) phazing: one pass over p1a p1b p2a p2b; a flagged position is dragged in (dragIn + inline runSwitch) before
    the rest of the tail. The tail stops here when a flagged position remains at or after `cursor` (0 for a fresh
    action), recording a continuation; the forced switch runs through the single switch-in site of the next
    micro-step (run_light `tail`), which advances the cursor and calls this again (ADR-107 §3.2). The order of
    work is PS's; only its position in the compiled step changes."""
    on = jnp.asarray(on) & (st.meta.phase != S.DONE)
    fl, _ = _flagged(st, jnp.asarray(cursor, I32), on)
    defer = jnp.any(fl)
    sc = st.scratch
    st = st.replace(scratch=sc.replace(
        tail_pending=jnp.where(on, defer, sc.tail_pending),
        tail_kind=jnp.where(on & defer, kind, sc.tail_kind).astype(I8),
        tail_pos=jnp.where(on, jnp.where(defer, cursor, 0), sc.tail_pos).astype(I8)))
    on = on & ~defer
    # (b) faints + win
    st = F.resolve_faints(st, dex, on, check_win_if_no_faints=True)
    on = on & (st.meta.phase != S.DONE)
    # (c) end-of-queue faint flags
    _, nk, anyv = Q.head(st.queue)
    st = F.check_fainted(st, on & ~anyv)
    # (d) eachEvent('Update') unless the action was `start` or the next one is an instaswitch (PS :2924-2929);
    #     EmergencyExit: M4
    # (e) switch requests, with runPursuitActivation's Update per flagged mon
    # The five Updates (d, then one per side x slot in e) run as one fori_loop over i = 0..4, in PS order, so the
    # Update handlers are traced once per post_action, not five times (compile size): i == 0 is (d) + EmergencyExit;
    # i = 1 + 2 * side + slot is (e) for that position, the side's flags / canSwitch read at its first slot (after
    # the previous side's Updates, as before) and its flags cleared after its last.
    from vgcjax.effects import berries as B
    from vgcjax.effects import moves_b2 as MB2
    upd = on & (kind != S.Q_START) & ~(anyv & (nk == S.Q_INSTASWITCH))
    rb_flag = opt_rb + 2 if (opt_rb := getattr(ids, "MOVE_REVIVALBLESSING", -1)) > 0 else -1

    def side_info(st, side):
        m = st.mons
        bs = st.sides.active[side].astype(I32)                                          # [2]
        rs = side * 4 + jnp.maximum(bs, 0)
        rv = jnp.stack([MB2.reviving(st, side, k) for k in range(2)])
        fl = (bs >= 0) & (mget(m.switch_flag, rs) != 0)
        cs = F.can_switch(st, side) > 0
        return dict(rs=rs, ok=bs >= 0, rv=rv, flagged=jnp.any(fl), rev_any=jnp.any(fl & rv), cs=cs,
                    clear=on & jnp.any(fl) & ~cs)

    def body(i, carry):
        st, rng, info, want = carry
        side = jnp.clip((i - 1) // 2, 0, 1)
        slot = jnp.clip((i - 1) % 2, 0, 1)
        e = i >= 1
        new_side = e & (slot == 0)
        info = jax.tree_util.tree_map(lambda a, b: jnp.where(new_side, a, b), side_info(st, side), info)
        r = info["rs"][slot]
        sf = mget(st.mons.switch_flag, r)
        go_e = e & on & info["cs"] & info["ok"][slot] & (sf != 0) & (sf != rb_flag) & (mget(st.mons.hp, r) > 0)
        st, rng = B.update(st, dex, rng, jnp.where(e, go_e, upd))
        # after (d): EmergencyExit
        if residual_hp is not None:   # the residual action: runEvent('EmergencyExit') per residualPokemon (PS :2926-2929)
            from vgcjax.effects import ability_reactions as AR
            refs_r, hp0 = residual_hp
            for k in range(4):
                st = AR.emergency_exit(st, refs_r[k], hp0[k], (i == 0) & upd & (refs_r[k] >= 0))
        if switch_hp is not None:     # a runSwitch action: runEvent('EmergencyExit', action.pokemon, ..., its hp
            from vgcjax.effects import ability_reactions as AR   # before runSwitch) (PS :2932-2934; hazard damage)
            s_ref, s_hp0 = switch_hp
            st = AR.emergency_exit(st, jnp.maximum(s_ref, 0), s_hp0, (i == 0) & on & (s_ref >= 0))
        # end of a side: clear its flags (but a Revival Blessing slot's) when it cannot switch; record the request
        end_side = e & (slot == 1)
        m = st.mons
        for k in range(2):
            m = m.replace(switch_flag=mset(m.switch_flag, info["rs"][k], 0,
                                           end_side & info["clear"] & info["ok"][k] & ~info["rv"][k]))
        st = st.replace(mons=m)
        w = on & info["flagged"] & (info["cs"] | info["rev_any"])
        want = jnp.where(end_side & (jnp.arange(2) == side), w, want)
        return st, rng, info, want

    info0 = side_info(st, 0)
    st, rng, _, want = jax.lax.fori_loop(0, 5, body, (st, rng, info0, jnp.zeros(2, bool)))
    pause = want[0] | want[1]
    meta = st.meta
    return st.replace(meta=meta.replace(phase=jnp.where(pause, S.SWITCH, meta.phase).astype(I8))), rng


def residual(st, dex, rng, on, resume=False):
    """PS residual action (sim/battle.ts:2851-2858): updateSpeed, fieldEvent('Residual') (effects/fieldevent.py).
    `resume`: the walk continues after a Future Sight hit (effects/batch9b.py; no second updateSpeed)."""
    on = jnp.asarray(on)
    st = C.update_speed(st, dex, on)
    return FE.residual(st, dex, rng, on | jnp.asarray(resume))


def end_turn(st, dex, cfg, on) -> S.State:
    """PS: sim/battle.ts:1640-1818 endTurn (04 §11.3)."""
    on = jnp.asarray(on)
    meta = st.meta
    turn = meta.turn.astype(I32) + on.astype(I32)
    m = st.mons
    for side in range(2):
        for slot in range(2):
            b = st.sides.active[side, slot].astype(I32)
            r = side * 4 + jnp.maximum(b, 0)
            go = on & (b >= 0)
            reset = go & (turn != 1)
            m = m.replace(
                move_last_turn_result=mset(m.move_last_turn_result, r, mget(m.move_this_turn_result, r), go),
                move_this_turn_result=mset(m.move_this_turn_result, r, S.MR_UNDEF, go),
                move_this_turn=mset(m.move_this_turn, r, 0, go),
                newly_switched=mset(m.newly_switched, r, False, go),
                used_item_this_turn=mset(m.used_item_this_turn, r, False, reset),
                stats_raised_this_turn=mset(m.stats_raised_this_turn, r, False, reset),
                stats_lowered_this_turn=mset(m.stats_lowered_this_turn, r, False, reset),
                hurt_this_turn=mset(m.hurt_this_turn, r, -1, reset),
                attacked_by=mset(m.attacked_by, r, 0, go),        # attackedBy thisTurn = false (PS :1719-1726)
                move_disabled=mset(m.move_disabled, r, jnp.zeros(4, I8), go),   # DisableMove hooks (M3)
                trapped=mset(m.trapped, r, 0, go),                              # TrapPokemon hooks (M3)
                active_turns=mset(m.active_turns, r, mget(m.active_turns, r) + 1, go & ~mget(m.fainted, r)),
            )
            from vgcjax.effects import batch9a as B9A               # attackedBy: thisTurn false / splice (PS :1720)
            m = B9A.end_turn_attacked(st, m, r, go)
    st = st.replace(mons=m)
    # DisableMove (PS :1702-1714): runEvent('DisableMove', pokemon) (volatile / ability / item handlers: M3+), then
    # singleEvent('DisableMove', move) per move slot ([C] Fake Out)
    from vgcjax.effects import conditions as CO
    from vgcjax.effects import hooks as H
    move_handlers = [h for h in H.registered(ids.HOOK_DISABLEMOVE) if CO.MOVE_RANGE[0] <= h.effect < CO.MOVE_RANGE[1]]
    for side in range(2):
        for slot in range(2):
            b = st.sides.active[side, slot].astype(I32)
            r = side * 4 + jnp.maximum(b, 0)
            go = on & (b >= 0)
            from vgcjax.effects import disables as DS     # the volatiles' DisableMove (Taunt, choicelock)
            # runEvent('DisableMove', pokemon) finds no handlers for a fainted active (isActive false since
            # faintMessages); the moves' singleEvents below still run
            ev_on = go & ~mget(st.mons.fainted, r)
            st, _ = DS.disable_moves(st, dex, None, r, ev_on)
            from vgcjax.effects import moves_b1 as MB1
            st = MB1.disable_moves(st, dex, r, ev_on)                    # Throat Chop
            # ... but the field's handlers are still found (findEventHandlers :1106): Gravity onDisableMove
            from vgcjax.effects import batch8b as B8B
            m = st.mons
            fdis = B8B.gravity_disable(st, dex, r, mget(m.move_disabled, r), go & mget(m.fainted, r))
            st = st.replace(mons=m.replace(move_disabled=mset(m.move_disabled, r, fdis.astype(m.move_disabled.dtype),
                                                              go & mget(m.fainted, r))))
            for h in move_handlers:          # each registered move handler once per active mon that knows the move
                knows = jnp.any(C.eff_move(mget(st.mons.move_ids, r)) == h.effect)
                hc = H.HookCtx.make(r, -1, h.effect)
                hc2, st2, _ = h.fn(hc, st, dex, None)
                st = jax.tree_util.tree_map(lambda a, b_: jnp.where(go & knows, a, b_), st2, st)
            # flags.cantusetwice and pokemon.lastMove is this slot's move -> disableMove (Gigaton Hammer)
            m = st.mons
            mids = mget(m.move_ids, r).astype(I32)
            w, bit = ids.MF_CANTUSETWICE
            ctw = ((dex.move_flags[mids, w] >> bit) & 1) == 1
            hit = go & ctw & (mids == mget(m.last_move, r).astype(I32)) & (mids > 0)
            dis = mget(m.move_disabled, r)
            st = st.replace(mons=m.replace(move_disabled=mset(m.move_disabled, r, jnp.where(hit, 1, dis).astype(
                dis.dtype), go)))
            # runEvent('TrapPokemon') (PS :1743-1744): Shadow Tag onFoeTrapPokemon -> tryTrap(true) ('hidden') for
            # a mon without Shadow Tag next to a holder; trapping-immune (Ghost) mons are not trapped
            # partiallytrapped onTrapPokemon -> tryTrap() (trapped = true; a later hidden tryTrap keeps true)
            from vgcjax.effects import ability_reactions as AR
            from vgcjax.effects import volatiles as VO
            m = st.mons
            from vgcjax.effects import batch_utility as BU      # the trapped volatile (No Retreat): tryTrap()
            from vgcjax.effects import batch7c as B7            # Octolock onTrapPokemon: tryTrap()
            from vgcjax.effects import batch8a as B8A           # Fairy Lock onTrapPokemon: tryTrap()
            from vgcjax.effects import batch_md as BMD          # commanded / commanding: trapped = true
            # a fainted active (isActive false) finds only the field's handlers: Fairy Lock's tryTrap() still traps
            # it (PS dd7a835 runTrappingImmunity has no fainted check, unlike runStatusImmunity before)
            st = st.replace(mons=m.replace(trapped=mset(m.trapped, r, 1, (ev_on & (VO.partially_trapped(st, r) |
                                                                                     BU.trapped_volatile(st, dex, r) |
                                                                                     B7.octolock_trapped(st, r) |
                                                                                     BMD.commander_trapped(st, r))) |
                                                        (go & B8A.fairylock_trapped(st, dex, r)))))
            m = st.mons
            st = st.replace(mons=m.replace(trapped=mset(m.trapped, r, 2, ev_on & AR.shadow_tagged(st, dex, r) &
                                                         (mget(m.trapped, r) == 0))))
            # getMoveRequestData (sim/pokemon.ts:1105-1108): a locked move sets pokemon.trapped = true
            from vgcjax.effects import locked as LK
            m = st.mons
            st = st.replace(mons=m.replace(trapped=mset(m.trapped, r, 1, go & LK.locked(st, r)[0])))
    m = st.mons
    sides = st.sides
    sides = sides.replace(fainted_last_turn=jnp.where(on, sides.fainted_this_turn, sides.fainted_last_turn),
                          fainted_this_turn=jnp.where(on, False, sides.fainted_this_turn))
    tie = on & (turn > 1000)
    cap = on & (turn > cfg.max_turns) & ~tie
    phase = jnp.where(on, S.MOVE, meta.phase)
    phase = jnp.where(tie | cap, S.DONE, phase)
    winner = jnp.where(tie, 2, meta.winner)
    meta = meta.replace(turn=turn.astype(I16), mid_turn=jnp.where(on, False, meta.mid_turn),
                        last_successful_move=jnp.where(on, 0, meta.last_successful_move).astype(I16),
                        phase=phase.astype(I8), winner=winner.astype(I8),
                        ended_reason=jnp.where(tie, S.END_PS_TIE, jnp.where(cap, S.END_TURN_CAP, meta.ended_reason)).astype(I8))
    sc = st.scratch
    z = jnp.zeros((), I16)
    sc = sc.replace(select_ord=jnp.where(on, z, sc.select_ord), runswitch_ord=jnp.where(on, z, sc.runswitch_ord),
                    fieldevent_ord=jnp.where(on, z, sc.fieldevent_ord), eachevent_ord=jnp.where(on, z, sc.eachevent_ord),
                    mulhook_ord=jnp.where(on, z, sc.mulhook_ord), insert_ord=jnp.where(on, z, sc.insert_ord),
                    move_actions=jnp.where(on, jnp.zeros((2, 4), I8), sc.move_actions))
    q = st.queue
    q = q.replace(valid=jnp.where(on, False, q.valid))
    st = st.replace(mons=m, sides=sides, meta=meta, scratch=sc, queue=q)
    return EV.emit(st, on & ~tie, EV.EV_TURN, v1=turn)                  # PS: sim/battle.ts:1802 add('turn', turn)


# ------------------------------------------------------------------ micro-steps
def active(st):
    """Mid-turn work may remain: the MOVE phase after a commit (mid_turn); not awaiting a decision, not ended."""
    return (st.meta.phase == S.MOVE) & st.meta.mid_turn


def micro(st, dex, rng, cfg):
    """One micro-step (module docstring). Returns (st, rng)."""
    act = active(st)
    q = st.queue
    _, hk, anyv = Q.head(q)
    # a pending runAction tail (forced switch) resumes before any new action is selected
    tail = act & st.scratch.tail_pending & ~st.exec.in_move
    tail_kind, tail_pos = st.scratch.tail_kind.astype(I32), st.scratch.tail_pos.astype(I32)
    # a pending Magic Bounce reflection starts before any new action (it belongs to the running move action)
    bounce = act & st.scratch.bounce_pending & ~st.exec.in_move
    resume = act & st.scratch.res_pending & ~st.exec.in_move & ~bounce   # a suspended move continues (step 2)
    # a Future Sight hit scheduled by the suspended residual walk (effects/batch9b.py) runs before the walk resumes
    from vgcjax.effects import batch9b as B9B
    fut = act & B9B.pending(st) & ~st.exec.in_move & ~tail & ~bounce & ~resume
    go = act & ~st.exec.in_move & anyv & (hk != S.Q_RESIDUAL) & ~tail & ~bounce & ~resume & ~fut  # residual: once/call
    # tied entries share an order class, so the head's kind gives the step_tag of the SELECT tie record
    st = C.set_step(st, _lookup(STEP_TAG, hk, ids.STEP_COMMIT), -1, -1, 0, go)
    st, rng, idx, passes = Q.select(st, dex, rng, go)
    from vgcjax.effects import batch_md as BMD          # Mirror Herb: pending foe boosts belong to one action
    st = BMD.mirror_herb_clear(st, go)
    q = st.queue
    kind = q.kind[idx]
    ref = Q.entry_ref(q)[idx]
    is_move = kind == S.Q_MOVE
    tag, actor, subj, aord = entry_step_ctx(st, kind, ref, q.move_id[idx], is_move)
    st = C.set_step(st, tag, actor, subj, aord, go)
    run = go & passes                     # early-returning actions skip runAction's tail too
    sc = st.scratch
    st = st.replace(scratch=sc.replace(move_actions=mset(sc.move_actions, ref, mget(sc.move_actions, ref) + 1,
                                                         run & is_move)))
    rs_ref = jnp.where(run & ~tail & (kind == S.Q_RUN_SWITCH) & (ref >= 0), ref, -1)   # pokemonOriginalHP (PS :2719)
    rs_hp0 = mget(st.mons.hp, jnp.maximum(rs_ref, 0)).astype(I32)
    st, rng = run_light(st, dex, rng, cfg, idx, run & ~is_move, tail=tail)
    sc = st.scratch
    bu = sc.bounce_u.astype(I32)
    st, rng, carry = MP.move_begin_front(st, dex, rng, cfg, jnp.where(bounce, bu // 4, q.side[idx]),
                                         jnp.where(bounce, bu % 4, q.actor_b[idx]),
                                         jnp.where(bounce, MP.BOUNCE_SLOT, q.move_slot[idx]),
                                         jnp.where(bounce, sc.bounce_move, q.move_id[idx]),
                                         jnp.where(bounce, 0, q.target_loc[idx]),
                                         jnp.where(bounce, sc.bounce_tgt.astype(I32), q.original_target[idx]),
                                         (run & is_move) | bounce,
                                         source_effect=jnp.where(bounce, 0, q.source_effect[idx].astype(I32)))
    sc = st.scratch
    carry = jax.tree_util.tree_map(lambda a, b_: jnp.where(resume, a, b_), sc.res, carry)
    st = st.replace(scratch=sc.replace(res_pending=sc.res_pending & ~resume))
    st, fcarry = B9B.future_start(st, dex, fut)                         # the future hit: trySpreadMoveHit steps 0-1
    carry = jax.tree_util.tree_map(lambda a, b_: jnp.where(fut, a, b_), fcarry, carry)
    st, rng = MP.move_begin_back(st, dex, rng, cfg, carry, hit_key=jnp.where(resume, sc.res_hit.astype(I32), 0))
    st = B9B.future_exec(st, fut)
    st, rng = MP.move_hit(st, dex, rng, cfg)
    move_done = st.exec.in_move & st.exec.stopped
    st, rng = MP.move_end(st, dex, rng, cfg)
    # a move that recorded a bounce is not finished: its reflection (then its runMove tail) runs first
    move_done = move_done & ~st.scratch.bounce_pending & ~st.scratch.res_pending
    st, fut_done = B9B.future_done(st, move_done)                       # no runAction tail: the walk resumes
    move_done = move_done & ~fut_done
    finished = (run & ~is_move) | move_done
    kind = jnp.where(move_done & ~run, S.Q_MOVE, kind)                  # a reflection ends its move action's tail
    st, rng = post_action(st, dex, rng, jnp.where(tail, tail_kind, kind), finished | tail,
                          cursor=jnp.where(tail, st.scratch.tail_pos.astype(I32), 0), switch_hp=(rs_ref, rs_hp0))
    done = (finished | tail) & ~st.scratch.tail_pending                 # the tail reached its end
    # end of runAction (PS: sim/battle.ts:2974-2982): when the action reached its tail (no early return, no switch
    # request) and the next action is a move, updateSpeed + getActionSpeed for every queued action, then re-sort
    _, nk, nany = Q.head(st.queue)
    st = Q.rekey(st, dex, done & active(st) & nany & (nk == S.Q_MOVE))
    # end of turn when the queue is drained and no move, tail, reflection or suspended residual is in progress
    return end_turn(st, dex, cfg, active(st) & ~st.exec.in_move & ~st.scratch.tail_pending &
                    ~st.scratch.bounce_pending & ~st.scratch.res_pending & ~B9B.suspended(st) &
                    ~jnp.any(st.queue.valid)), rng


def block_residual(st, dex, rng, cfg):
    """The residual action once everything before it ran (it is the last queue entry of a turn): selected outside the
    micro-steps so the residual walk is traced once per step call, then the runAction tail and end of turn."""
    q = st.queue
    _, hk, anyv = Q.head(q)
    from vgcjax.effects import batch9b as B9B
    idle = active(st) & ~st.exec.in_move & ~st.scratch.tail_pending & ~st.scratch.bounce_pending & \
        ~st.scratch.res_pending & ~B9B.pending(st)
    # a walk suspended for a Future Sight hit (effects/batch9b.py) resumes once the hit ran
    resume = idle & B9B.rs_pending(st)
    go = idle & ~B9B.rs_pending(st) & anyv & (hk == S.Q_RESIDUAL)
    st = C.set_step(st, ids.STEP_RESIDUAL, -1, C.eff_action("residual"), 0, go | resume)
    idx = jnp.argmax(q.valid & (q.kind == S.Q_RESIDUAL))
    st = st.replace(queue=q.replace(valid=q.valid.at[idx].set(jnp.where(go, False, q.valid[idx]))))
    # residualPokemon: the actives' hp before the residual (getAllActive order); kept across a suspension
    act = st.sides.active.reshape(4).astype(I32)
    rrefs = (jnp.arange(4) // 2) * 4 + jnp.maximum(act, 0)
    alive = (act >= 0) & ~mget(st.mons.fainted, rrefs)
    sc = st.scratch
    saved = sc.rs_rows[S.RS_K].astype(I32)
    rs_refs = jnp.where(resume, saved[:4], jnp.where(alive, rrefs, -1))
    rs_hp = jnp.where(resume, saved[4:], mget(st.mons.hp, rrefs).astype(I32))
    st = st.replace(scratch=sc.replace(rs_rows=sc.rs_rows.at[S.RS_K].set(
        jnp.concatenate([rs_refs, rs_hp]).astype(I16))))
    res_hp = (rs_refs, rs_hp)
    st, rng = residual(st, dex, rng, go, resume)
    done = (go | resume) & ~B9B.suspended(st)
    st, rng = post_action(st, dex, rng, S.Q_RESIDUAL, done, residual_hp=res_hp)
    return end_turn(st, dex, cfg, active(st) & ~st.exec.in_move & ~st.scratch.tail_pending &
                    ~st.scratch.bounce_pending & ~st.scratch.res_pending & ~B9B.suspended(st) &
                    ~jnp.any(st.queue.valid)), rng


def run_until_decision(st, dex, rng, cfg):
    st, rng = jax.lax.fori_loop(0, cfg.micro_steps, lambda i, c: micro(c[0], dex, c[1], cfg), (st, rng))
    st, rng = block_residual(st, dex, rng, cfg)
    # work left for the next call: continuation phase (no decision)
    from vgcjax.effects import batch9b as B9B
    pending = active(st) & (jnp.any(st.queue.valid) | st.exec.in_move | st.scratch.tail_pending |
                            st.scratch.bounce_pending | st.scratch.res_pending | B9B.suspended(st))
    return st.replace(meta=st.meta.replace(phase=jnp.where(pending, S.CONT, st.meta.phase).astype(I8))), rng


# ------------------------------------------------------------------ step
def step(st: S.State, actions, key, cfg, dex, forced: R.ForcedOutcomes | None = None):
    """actions: i32[2] (PREVIEW: 0..359; MOVE/SWITCH: joint index slot0*29 + slot1; ignored in CONT).
    Returns (st', rng)."""
    if cfg.closed_sheets and not cfg.events:
        raise ValueError("EngineConfig.closed_sheets needs events=True (reveals are folded from PublicEvents)")
    with EV.enabled(cfg.events):
        return _step(st, actions, key, cfg, dex, forced)


def _step(st: S.State, actions, key, cfg, dex, forced):
    log = R.DrawLog.empty(cfg.draw_log_size) if cfg.draw_log else None
    rng = R.make_rng(key, st.meta.step_counter, forced=forced if cfg.forced else None, log=log)
    cont = st.meta.phase == S.CONT
    # PublicEvents "new this step" span a whole decision, continuation calls included
    st = st.replace(events=st.events.replace(step_start=jnp.where(cont, st.events.step_start, st.events.count)))
    done = st.meta.phase == S.DONE
    phase = st.meta.phase
    st, actions = REQ.sanitize(st, dex, jnp.asarray(actions, I32))
    slots = [(actions[s] // 29, actions[s] % 29) for s in range(2)]
    st = commit_preview(st, dex, actions, (phase == S.PREVIEW) & ~done)
    st, rng = run_start(st, dex, rng, (phase == S.PREVIEW) & ~done)
    st, rng = commit_move(st, dex, rng, slots, (phase == S.MOVE) & ~done)
    st = commit_switch(st, dex, slots, (phase == S.SWITCH) & ~done)
    st = st.replace(meta=st.meta.replace(phase=jnp.where(((phase == S.SWITCH) | cont) & ~done, S.MOVE,
                                                         st.meta.phase).astype(I8)))
    st, rng = run_until_decision(st, dex, rng, cfg)
    st = EV.flush_alias(st)
    if cfg.closed_sheets:                                # Bo1 reveals (08 §4; battle/revealed.py)
        from vgcjax.battle import revealed as RV
        st = RV.update(st, dex)
    meta = st.meta
    st = st.replace(meta=meta.replace(step_counter=meta.step_counter + 1, error_flags=meta.error_flags | rng.err))
    return st, rng
