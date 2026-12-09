"""Battle state pytree (03 §4). One battle; vmap adds the batch dimension.

Mon arrays have leading dims [2 sides, 4 brought]; a mon is addressed by ref = side*4 + b. Team-sheet data is [2, 6].
Field semantics follow PS (ADR-007); comments name the PS field each mirrors.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from vgcjax.data import ids

I8, I16, I32, U32 = jnp.int8, jnp.int16, jnp.int32, jnp.uint32
QMAX = 14            # 04 §12
FAINTQ = 8
NE = 64              # PublicEvents ring (03 §4.7; 64: a long turn's records fit, so Bo1 belief updates see them)
RS_K = 16            # stored residual-walk rows (effects/fieldevent.py K_RES; Future Sight suspension)
K_ATT = 8
NV = ids.VOL_END - ids.VOL_BASE
NSC = ids.SIDE_END - ids.SIDE_BASE
NSL = ids.SLOT_END - ids.SLOT_BASE
NPW = ids.PW_END - ids.PW_BASE
WV = (NV + 31) // 32
# volatiles whose effect state holds more than a duration (ADR-107 compact layout): their fields live in vol_fx;
# every other volatile keeps only its duration (vol_dur). effects/conditions.py checks declarations against this.
VOL_STATEFUL = tuple(c for c in ("choicelock", "confusion", "disable", "encore", "helpinghand", "stall", "twoturnmove",
                                "yawn", "partiallytrapped", "substitute", "attract", "leechseed",
                                "allyswitch", "dragoncheer", "metronome",                          # effects/batch7a.py
                                "lockedmove", "counter", "mirrorcoat", "octolock", "focuspunch",   # effects/batch7c.py
                                "stockpile")                                                       # effects/batch8a.py
                     if c in ids.CONDITIONS)
NVF = max(len(VOL_STATEFUL), 1)
VOL_FIDX = np.array([VOL_STATEFUL.index(ids.CONDITIONS[ids.VOL_BASE + k]) if ids.CONDITIONS[ids.VOL_BASE + k]
                     in VOL_STATEFUL else -1 for k in range(NV)], np.int32)

# phases (03 §4.1)
PREVIEW, MOVE, SWITCH, DONE, CONT = 0, 1, 2, 3, 4   # CONT: mid-turn work left, no decision (ADR-104 option 4)
# queue kinds (03 §4.5)
Q_NONE, Q_BEFORE_TURN, Q_BEFORE_TURN_MOVE, Q_REVIVAL, Q_SWITCH, Q_INSTASWITCH, Q_RUN_SWITCH, Q_MEGA, \
    Q_PRIORITY_CHARGE, Q_MOVE, Q_RESIDUAL, Q_START = range(12)
# PS order classes (04 §5.1)
ORDER = {Q_INSTASWITCH: 3, Q_BEFORE_TURN: 4, Q_BEFORE_TURN_MOVE: 5, Q_REVIVAL: 6, Q_RUN_SWITCH: 101, Q_SWITCH: 103,
         Q_MEGA: 104, Q_PRIORITY_CHARGE: 107, Q_MOVE: 200, Q_RESIDUAL: 300, Q_START: 2}
# ended_reason
END_NONE, END_KO, END_TURN_CAP, END_PS_TIE, END_ERROR = range(5)
# move_this_turn_result codes (PS moveThisTurnResult): undefined / null / false / true
MR_UNDEF, MR_NULL, MR_FALSE, MR_TRUE = 0, 1, 2, 3


@struct.dataclass
class Team:
    """Team sheets (03 §3), sheet order. Static within a battle."""
    species: jax.Array   # i16[2,6]
    item: jax.Array      # i16[2,6]
    ability: jax.Array   # i16[2,6]
    nature: jax.Array    # i8[2,6]
    gender: jax.Array    # i8[2,6]  0 M, 1 F, 2 N
    moves: jax.Array     # i16[2,6,4]
    sp: jax.Array        # i8[2,6,6]


@struct.dataclass
class Meta:
    phase: jax.Array               # i8   PS requestState
    turn: jax.Array                # i16  battle.turn
    step_counter: jax.Array        # i32  RNG coordinate
    mid_turn: jax.Array            # bool battle.midTurn
    winner: jax.Array              # i8   -1 none, 0/1 side, 2 tie
    ended_reason: jax.Array        # i8
    effect_seq: jax.Array          # i32  battle.effectOrder counter
    last_move_battle: jax.Array    # i16  battle.lastMove (MoveId)
    last_successful_move: jax.Array  # i16 battle.lastSuccessfulMoveThisTurn
    error_flags: jax.Array         # u32
    faint_queue: jax.Array         # i8[8] refs, FIFO
    faint_queue_len: jax.Array     # i8
    speed_order: jax.Array         # i8[4] battle.speedOrder: field positions (side + 2*pos) by runSwitch speed sort
    faint_src: jax.Array           # i8[8] per faint_queue entry: the source ref when the effect is a Move, else -1


@struct.dataclass
class Sides:
    brought_sheet_idx: jax.Array   # i8[2,4]
    ps_order: jax.Array            # i8[2,4] side.pokemon order as brought indices
    active: jax.Array              # i8[2,2] brought index in slot (incl. fainted); -1 before start
    pokemon_left: jax.Array        # i8[2]
    total_fainted: jax.Array       # i8[2]
    fainted_this_turn: jax.Array   # bool[2]
    fainted_last_turn: jax.Array   # bool[2]
    mega_used: jax.Array           # bool[2]
    side_cond_bits: jax.Array      # u32[2]   bit k = SIDE_BASE + k
    side_cond_state: jax.Array     # i16[2,NSC,4] duration, layers, seq, extra
    side_cond_ext: jax.Array       # i8[2,NSC] durationCallback result - the condition's base duration, set when the
                                   #     condition is added (Light Clay +3). Not PS state (the projection ignores it):
                                   #     only env/obs.py reads it, to show the default-duration countdown (08 §4)
    side_cond_src: jax.Array       # i8[2,NSC] the source ref (side*4+b, -1 none) at add time: obs-only, whether the
                                   #     observer knows the source's item (08 §4.4)
    slot_cond_bits: jax.Array      # u32[2,2]
    slot_cond_state: jax.Array     # i16[2,2,NSL,6]
    mh_pend: jax.Array             # i16[2,7] Mirror Herb onFoeAfterBoost boosts pending for side s's holders (effects/
                                   #     batch_md.py: merged into their itemState at the herb's triggers)
    mh_pos: jax.Array              # i8[2,7] the first pending boost's key order


@struct.dataclass
class Mons:
    sheet_idx: jax.Array           # i8[2,4]
    species: jax.Array             # i16  current forme
    base_species: jax.Array        # i16
    types: jax.Array               # i8[2,4,2] (-1 none)
    added_type: jax.Array          # i8
    stats: jax.Array               # i16[2,4,5] storedStats
    hp: jax.Array                  # i16
    maxhp: jax.Array               # i16
    ability: jax.Array             # i16
    base_ability: jax.Array        # i16
    ability_state: jax.Array       # i16[2,4,4]
    ability_seq: jax.Array         # i32 abilityState.effectOrder
    ability_state_of: jax.Array    # i16 abilityState.id: the ability whose keys ability_state holds (PS keeps the
                                   #     state when clearVolatile resets the ability to baseAbility)
    item: jax.Array                # i16
    item_state: jax.Array          # i16[2,4,2]
    item_seq: jax.Array            # i32
    last_item: jax.Array           # i16
    nature: jax.Array              # i8
    sp: jax.Array                  # i8[2,4,6]
    move_ids: jax.Array            # i16[2,4,4]
    pp: jax.Array                  # i8[2,4,4]
    maxpp: jax.Array               # i8[2,4,4]
    move_disabled: jax.Array       # i8[2,4,4] 0 / 1 true / 2 hidden
    move_used: jax.Array           # bool[2,4,4]
    status: jax.Array              # i8 ConditionId (0 none)
    status_state: jax.Array        # i16[2,4,4] slp startTime/time, tox stage, frz time; [3] = seq
    boosts: jax.Array              # i8[2,4,7]
    vol_bits: jax.Array            # u32[2,4,WV]
    vol_dur: jax.Array             # i16[2,4,NV] volatile duration (0 = none)
    vol_fx: jax.Array              # i16[2,4,NVF,4] fields 1..3 + presence of the VOL_STATEFUL volatiles
    fainted: jax.Array             # bool
    faint_queued: jax.Array        # bool
    is_active: jax.Array           # bool
    active_turns: jax.Array        # i16
    active_move_actions: jax.Array  # i16
    newly_switched: jax.Array      # bool
    being_called_back: jax.Array   # bool
    is_started: jax.Array          # bool
    switch_flag: jax.Array         # i16 0 false, 1 true, else source MoveId + 2
    force_switch_flag: jax.Array   # bool
    speed: jax.Array               # i16 cached pokemon.speed (signed)
    last_move: jax.Array           # i16 MoveId
    last_move_used: jax.Array      # i16
    last_move_used_type: jax.Array  # i8 lastMoveUsed.type: the ActiveMove's type after ModifyType (Conversion 2)
    last_move_target_loc: jax.Array  # i8
    move_this_turn: jax.Array      # i16
    move_this_turn_result: jax.Array  # i8 MR_*
    move_last_turn_result: jax.Array  # i8
    hurt_this_turn: jax.Array      # i16 -1 = null
    last_damage: jax.Array         # i16
    times_attacked: jax.Array      # i8
    attacked_by: jax.Array         # i16 bit r: attackedBy has {source: ref r, damage > 0, thisTurn} (sim/pokemon.ts:938-949
                                   #     gotAttacked; sim/battle.ts:1719-1726 endTurn clears thisTurn; Avalanche, batch 8b)
    stats_raised_this_turn: jax.Array  # bool
    stats_lowered_this_turn: jax.Array  # bool
    used_item_this_turn: jax.Array  # bool
    trapped: jax.Array             # i8 0 / 1 true / 2 hidden
    can_mega: jax.Array            # bool canMegaEvo
    weight_hg: jax.Array           # i16
    previously_switched_in: jax.Array  # i8
    transformed: jax.Array         # bool pokemon.transformed (effects/batch_copy.py transform_into)
    base_slots: jax.Array          # i16[2,4,4] baseMoveSlots pp | disabled << 8 while transformed (moves / maxpp come
                                   #     from the team sheet; clearVolatile restores them: battle/switching.py)
    mold_saved: jax.Array          # i16 Mold Breaker (effects/batch_reactive.py): 0, the masked breakable ability, or
                                   #     -1 for the active Mold Breaker mover
    hero_msg: jax.Array            # bool pokemon.heroMessageDisplayed (Zero to Hero, effects/batch8c.py); also
                                   #     pokemon.bondTriggered (Battle Bond, effects/batch_md.py): disjoint species
    mh_order: jax.Array            # i32 Mirror Herb effectState.boosts key insertion order: 3-bit rank per stat
                                   #     (effects/batch_md.py; the values live in item_state)
    dmg_by: jax.Array              # i16[2,4,8,4] attackedBy: per source ref the latest numeric entry (seq (0 none),
                                   #     damage, slot side*2+pos, thisTurn); effects/batch9a.py got_attacked


@struct.dataclass
class Field:
    weather: jax.Array             # i16 ConditionId
    weather_state: jax.Array       # i16[3] duration, seq, source
    terrain: jax.Array             # i16
    terrain_state: jax.Array       # i16[3]
    pw_bits: jax.Array             # u32
    pw_state: jax.Array            # i16[NPW,3]
    dur_ext: jax.Array             # i8[2] weather, terrain: durationCallback result - base duration when set (Heat
                                   #     Rock / Terrain Extender +3); obs-only like Sides.side_cond_ext
    dur_src: jax.Array             # i8[2] weather, terrain: source ref when set (-1 none); obs-only


@struct.dataclass
class Queue:
    valid: jax.Array               # bool[Q]
    prepend: jax.Array             # bool[Q]
    kind: jax.Array                # i8[Q]
    order: jax.Array               # i16[Q]
    priority10: jax.Array          # i16[Q]
    frac10: jax.Array              # i8[Q]
    speed: jax.Array               # i16[Q]
    side: jax.Array                # i8[Q]
    actor_b: jax.Array             # i8[Q]
    move_slot: jax.Array           # i8[Q]
    move_id: jax.Array             # i16[Q]
    target_loc: jax.Array          # i8[Q]
    original_target: jax.Array     # i8[Q] ref or -1
    mega: jax.Array                # bool[Q]
    switch_target_b: jax.Array     # i8[Q]
    source_effect: jax.Array       # i16[Q]
    seq: jax.Array                 # i16[Q] insertion order (stable tiebreak)


@struct.dataclass
class MoveCarry:
    """move_begin's front (runMove / useMove up to trySpreadMoveHit step 1) -> back (steps 2-5, hit-loop setup).
    A Magic Bounce inside step 1 with other targets still hit suspends the move here (Scratch.res)."""
    u: jax.Array
    move: jax.Array
    targets: jax.Array             # i32[3]
    tv: jax.Array                  # bool[3]
    smart: jax.Array
    spread: jax.Array
    spread_hit: jax.Array
    fail0: jax.Array               # a false result in steps 0-1 (atLeastOneFailure)
    a_type: jax.Array
    a_bp: jax.Array
    a_acc: jax.Array
    on: jax.Array
    go_rm: jax.Array
    go_um: jax.Array
    has_t: jax.Array
    side_field: jax.Array
    on_ts: jax.Array
    side_on: jax.Array
    pre_ok: jax.Array
    pre_notfail: jax.Array
    tm_null: jax.Array
    abort: jax.Array
    a_phys: jax.Array              # bool Shell Side Arm Physical (effects/batch9a.py ssa_physical)


def empty_carry() -> MoveCarry:
    i, b = jnp.zeros((), I32), jnp.zeros((), bool)
    return MoveCarry(u=i, move=i, targets=jnp.full(3, -1, I32), tv=jnp.zeros(3, bool), smart=b, spread=b,
                     spread_hit=b, fail0=b, a_type=i, a_bp=i, a_acc=i, on=b, go_rm=b, go_um=b, has_t=b, side_field=b,
                     on_ts=b, side_on=b, pre_ok=b, pre_notfail=b, tm_null=b, abort=b, a_phys=b)


@struct.dataclass
class Scratch:
    """Per-turn scratch (03 §4.6); ordinals persist across SWITCH steps and reset in end_turn."""
    select_ord: jax.Array          # i16
    runswitch_ord: jax.Array       # i16
    fieldevent_ord: jax.Array      # i16
    eachevent_ord: jax.Array       # i16
    mulhook_ord: jax.Array         # i16
    insert_ord: jax.Array          # i16 runSwitch insertions this turn (RUNSWITCH_INSERT_TIE sub, contract v2)
    move_actions: jax.Array        # i8[2,4] move actions started this turn (action_ord source)
    queue_seq: jax.Array           # i16 next queue insertion seq
    # step context of the running action (contract §3.1)
    step_tag: jax.Array            # i8
    step_actor: jax.Array          # i8 ref or -1
    step_subject: jax.Array        # i16 EffectId or -1
    action_ord: jax.Array          # i8
    cur_select_ord: jax.Array      # i16
    # runAction tail continuation (ADR-107 §3.2): a forced switch interrupts the tail; it resumes in a later micro-step
    tail_pending: jax.Array        # bool the tail stopped before its forced switches were done
    tail_kind: jax.Array           # i8 queue kind of the action whose tail is pending
    tail_pos: jax.Array            # i8 next active position (p1a p1b p2a p2b = 0..3) to scan for forceSwitchFlag
    # Magic Bounce: the reflected move runs (useMove) right after the bouncing move's hits, before that move's runMove
    # tail, which is stashed (orig_*) and run once the reflected move ends
    bounce_pending: jax.Array      # bool a bounce was recorded; the next micro-step starts it
    bounce_running: jax.Array      # bool the running move is a reflected one (move.hasBounced)
    bounce_u: jax.Array            # i8 holder ref (the reflected move's user)
    bounce_move: jax.Array         # i16 MoveId
    bounce_tgt: jax.Array          # i8 the original user (the reflected move's target)
    orig_u: jax.Array              # i8 the bouncing move's user
    orig_move: jax.Array           # i16
    orig_t0: jax.Array             # i8 its targets[0]
    orig_mr: jax.Array             # i8 its moveThisTurnResult
    orig_result: jax.Array         # bool its moveResult
    orig_go_rm: jax.Array          # bool
    orig_on_rm: jax.Array          # bool
    res_pending: jax.Array         # bool a move suspended in step 1 (Magic Bounce with other targets) resumes next
    res: MoveCarry                 # its carry
    res_hit: jax.Array             # i8 the reflection's move.hit (activeMove is not restored: the resumed steps' key)
    # Mold Breaker (move.ignoreAbility, effects/batch_forme.py): while battle.activeMove ignores abilities, every
    # other mon's breakable ability is parked here (-1 = not parked) and reads as none; restored at clearActiveMove
    mb_active: jax.Array           # bool
    mb_saved: jax.Array            # i16[2,4]
    # Future Sight (effects/batch9b.py): a futuremove slot condition ending in the residual walk schedules its hit
    # (trySpreadMoveHit, run by the next micro-step through move_begin_back); the walk is suspended meanwhile and
    # resumes after it with its stored handler rows
    fut: jax.Array                 # i16[10] the future hit / suspended walk (effects/batch9b.py F_* slots)
    rs_rows: jax.Array             # i16[RS_K + 1, 8] the walk's rows in execution order (effects/fieldevent.py);
                                   #   row RS_K: residualPokemon refs [0:4] and their hp before the residual [4:8]


@struct.dataclass
class Events:
    """PublicEvents ring buffer (03 §4.7): records [t, kind, actor, target, move, v1, v2, flags] (vgcjax/battle/events.py).
    `count` is the total ever written (slot = count % NE); `step_start` = count when the current step began."""
    buf: jax.Array                 # i16[NE, 8]
    count: jax.Array               # i32
    step_start: jax.Array          # i32
    last_move: jax.Array           # i32 absolute index of the last MOVE record (attrLastMove target), -1 = none
    alias: jax.Array               # i8[8] PS pokemon.illusion (Illusion): the ref protocol lines show for this mon
                                   #       (-1 = itself); only PublicEvents read it (effects/batch_forme.py)
    fin: jax.Array                 # i32 records [0, fin) already have `alias` applied (events.flush_alias)
    rev: jax.Array                 # i32[REV_N] Bo1 public reveals, a packed Revealed (one leaf: whole-state selects
                                   #   stay one op; EngineConfig.closed_sheets; vgcjax/battle/revealed.py)


@struct.dataclass
class Revealed:
    """What a Bo1 (closed team sheet) player has seen of each sheet set, by [side, sheet index], folded from the
    PublicEvents each step (vgcjax/battle/revealed.py update; only maintained when EngineConfig.closed_sheets)."""
    item: jax.Array                # i16[2, 6] the sheet item once revealed (0 = unknown)
    ability: jax.Array             # i16[2, 6] the sheet ability once revealed (0 = unknown)
    moves: jax.Array               # i16[2, 6, 4] revealed moves in reveal order (0 = none)
    taint: jax.Array               # i8[2, 6] bits: 1 item / 2 ability / 4 moves no longer the sheet's (Trick, Skill
                                   #   Swap, Transform, Mega ...: later reveals ignored); 8 item gone (public)
    prev: jax.Array                # i32[3] last MOVE record this turn (actor, move, target), -1 = none
    cursor: jax.Array              # i32 absolute index of the next PublicEvents record to fold
    overflow: jax.Array            # bool records lost to the ring before folding, or a fifth distinct move


_REV_LAYOUT = (("item", (2, 6), I16), ("ability", (2, 6), I16), ("moves", (2, 6, 4), I16), ("taint", (2, 6), I8),
               ("prev", (3,), I32), ("cursor", (), I32), ("overflow", (), bool))
REV_N = sum(int(np.prod(sh)) for _, sh, _ in _REV_LAYOUT)


def pack_revealed(rv: Revealed):
    """Revealed -> i32[REV_N] (Events.rev)."""
    return jnp.concatenate([jnp.ravel(getattr(rv, k)).astype(I32) for k, _, _ in _REV_LAYOUT])


def unpack_revealed(x) -> Revealed:
    out, o = {}, 0
    for k, sh, dt in _REV_LAYOUT:
        n = int(np.prod(sh))
        out[k] = x[o:o + n].reshape(sh).astype(dt)
        o += n
    return Revealed(**out)


def empty_revealed() -> Revealed:
    return Revealed(item=_z((2, 6), I16), ability=_z((2, 6), I16), moves=_z((2, 6, 4), I16), taint=_z((2, 6), I8),
                    prev=_z(3, I32, -1), cursor=_z((), I32), overflow=_z((), bool))


@struct.dataclass
class Exec:
    """A move in progress across micro-steps (ADR-104 option 4): what runMove / useMove / trySpreadMoveHit / the
    Champions hit loop keep on their stacks between hits (vgcjax/battle/move_pipeline.py move_begin/hit/end)."""
    in_move: jax.Array             # bool
    u: jax.Array                   # i32 user ref
    move: jax.Array                # i32 MoveId
    targets: jax.Array             # i32[3] refs (-1 none)
    tv: jax.Array                  # bool[3] targets left after immunity / accuracy
    spread: jax.Array              # bool spread modifier
    smart: jax.Array               # bool smartTarget still active
    spread_hit: jax.Array          # bool move.spreadHit
    on_rm: jax.Array               # bool runMove ran
    go_rm: jax.Array               # bool useMove ran (PP ok)
    go_um: jax.Array               # bool useMove got past the fainted / no-target checks
    has_t: jax.Array               # bool getMoveTargets found targets
    side_field: jax.Array          # bool side / field target (tryMoveHit path)
    on_ts: jax.Array               # bool trySpreadMoveHit ran
    on_hl: jax.Array               # bool the hit loop ran
    fail_any: jax.Array            # bool atLeastOneFailure
    pre_ok: jax.Array              # bool the Try / PrepareHit preamble passed
    pre_notfail: jax.Array         # bool the preamble's falsy result was NOT_FAIL
    side: jax.Array                # bool a side / field move (tryMoveHit: one moveHit, no hit-loop tails)
    hits: jax.Array                # i32 targetHits
    multiacc: jax.Array            # bool
    single: jax.Array              # bool one target
    h: jax.Array                   # i32 next hit number (1-based)
    hit_done: jax.Array            # i32 PS `hit` counter (1 + hits done)
    stopped: jax.Array             # bool no more hits
    null_damage: jax.Array         # bool
    dt: jax.Array                  # i32[3] damage[] tags (results.py)
    dv: jax.Array                  # i32[3] damage[] values
    lt: jax.Array                  # i32[3] last moveDamage tags
    lv: jax.Array                  # i32[3] last moveDamage values
    sub_null: jax.Array            # bool[3] the last hit's substitute nulled the target (targetsCopy[i] = null)
    total: jax.Array               # i32 move.totalDamage
    mtype: jax.Array               # i32 ActiveMove type after ModifyType / ModifyMove
    bp: jax.Array                  # i32 ActiveMove basePower after ModifyMove
    acc: jax.Array                 # i32 ActiveMove accuracy after ModifyMove (0 = true)
    act_t: jax.Array               # i32 battle.activeTarget after hitStepAccuracy (its loop's last target), -1 none
    tm_null: jax.Array             # bool TryMove returned null (a charge turn: effects/locked.py)
    phys: jax.Array                # bool Shell Side Arm's onModifyMove made it Physical (effects/batch9a.py ssa_dex)


def empty_exec() -> Exec:
    b, i, a3, b3 = _z((), bool), _z((), I32), _z(3, I32), _z(3, bool)
    return Exec(in_move=b, u=i, move=i, targets=_z(3, I32, -1), tv=b3, spread=b, smart=b, spread_hit=b, on_rm=b,
                go_rm=b, go_um=b, has_t=b, side_field=b, on_ts=b, on_hl=b, fail_any=b, pre_ok=b, pre_notfail=b,
                side=b, hits=i, multiacc=b, single=b,
                h=i, hit_done=i, stopped=_z((), bool, True), null_damage=b, dt=a3, dv=a3, lt=a3, lv=a3, sub_null=b3, total=i,
                mtype=i, bp=i, acc=i, tm_null=b, act_t=_z((), I32, -1), phys=b)


@struct.dataclass
class State:
    meta: Meta
    team: Team
    sides: Sides
    mons: Mons
    field: Field
    queue: Queue
    scratch: Scratch
    events: Events
    exec: Exec


def _z(shape, dt, fill=0):
    return jnp.full(shape, fill, dt)


def empty_queue() -> Queue:
    return Queue(valid=_z(QMAX, bool), prepend=_z(QMAX, bool), kind=_z(QMAX, I8), order=_z(QMAX, I16),
                 priority10=_z(QMAX, I16), frac10=_z(QMAX, I8), speed=_z(QMAX, I16), side=_z(QMAX, I8),
                 actor_b=_z(QMAX, I8, -1), move_slot=_z(QMAX, I8, -1), move_id=_z(QMAX, I16),
                 target_loc=_z(QMAX, I8), original_target=_z(QMAX, I8, -1), mega=_z(QMAX, bool),
                 switch_target_b=_z(QMAX, I8, -1), source_effect=_z(QMAX, I16), seq=_z(QMAX, I16))


def empty_mons() -> Mons:
    s = (2, 4)
    return Mons(
        sheet_idx=_z(s, I8, -1), species=_z(s, I16), base_species=_z(s, I16), types=_z(s + (2,), I8, -1),
        added_type=_z(s, I8), stats=_z(s + (5,), I16), hp=_z(s, I16), maxhp=_z(s, I16), ability=_z(s, I16),
        base_ability=_z(s, I16), ability_state=_z(s + (4,), I16), ability_seq=_z(s, I32),
        ability_state_of=_z(s, I16), item=_z(s, I16),
        item_state=_z(s + (2,), I16), item_seq=_z(s, I32), last_item=_z(s, I16), nature=_z(s, I8),
        sp=_z(s + (6,), I8), move_ids=_z(s + (4,), I16), pp=_z(s + (4,), I8), maxpp=_z(s + (4,), I8),
        move_disabled=_z(s + (4,), I8), move_used=_z(s + (4,), bool), status=_z(s, I8),
        status_state=_z(s + (4,), I16), boosts=_z(s + (7,), I8), vol_bits=_z(s + (WV,), U32),
        vol_dur=_z(s + (NV,), I16), vol_fx=_z(s + (NVF, 4), I16), fainted=_z(s, bool), faint_queued=_z(s, bool), is_active=_z(s, bool),
        active_turns=_z(s, I16), active_move_actions=_z(s, I16), newly_switched=_z(s, bool),
        being_called_back=_z(s, bool), is_started=_z(s, bool), switch_flag=_z(s, I16),
        force_switch_flag=_z(s, bool), speed=_z(s, I16), last_move=_z(s, I16), last_move_used=_z(s, I16), last_move_used_type=_z(s, I8),
        last_move_target_loc=_z(s, I8), move_this_turn=_z(s, I16), move_this_turn_result=_z(s, I8),
        move_last_turn_result=_z(s, I8), hurt_this_turn=_z(s, I16, -1), last_damage=_z(s, I16),
        times_attacked=_z(s, I8), attacked_by=_z(s, I16), stats_raised_this_turn=_z(s, bool), stats_lowered_this_turn=_z(s, bool),
        used_item_this_turn=_z(s, bool), trapped=_z(s, I8), can_mega=_z(s, bool), weight_hg=_z(s, I16),
        previously_switched_in=_z(s, I8), transformed=_z(s, bool), base_slots=_z(s + (4,), I16),
        mold_saved=_z(s, I16), hero_msg=_z(s, bool), mh_order=_z(s, I32), dmg_by=_z(s + (8, 4), I16))


def empty_scratch() -> Scratch:
    return Scratch(select_ord=_z((), I16), runswitch_ord=_z((), I16), fieldevent_ord=_z((), I16),
                   eachevent_ord=_z((), I16), mulhook_ord=_z((), I16), insert_ord=_z((), I16), move_actions=_z((2, 4), I8),
                   queue_seq=_z((), I16), step_tag=_z((), I8), step_actor=_z((), I8, -1),
                   step_subject=_z((), I16, -1), action_ord=_z((), I8), cur_select_ord=_z((), I16, -1),
                   tail_pending=_z((), bool), tail_kind=_z((), I8), tail_pos=_z((), I8),
                   bounce_pending=_z((), bool), bounce_running=_z((), bool), bounce_u=_z((), I8, -1),
                   bounce_move=_z((), I16), bounce_tgt=_z((), I8, -1), orig_u=_z((), I8, -1), orig_move=_z((), I16),
                   orig_t0=_z((), I8, -1), orig_mr=_z((), I8), orig_result=_z((), bool), orig_go_rm=_z((), bool),
                   orig_on_rm=_z((), bool), res_pending=_z((), bool), res=empty_carry(), res_hit=_z((), I8),
                   mb_active=_z((), bool), mb_saved=_z((2, 4), I16, -1),
                   fut=jnp.zeros(10, I16).at[2:4].set(-1), rs_rows=_z((RS_K + 1, 8), I16))


def empty_state(team: Team) -> State:
    meta = Meta(phase=_z((), I8, PREVIEW), turn=_z((), I16), step_counter=_z((), I32), mid_turn=_z((), bool),
                winner=_z((), I8, -1), ended_reason=_z((), I8), effect_seq=_z((), I32), last_move_battle=_z((), I16),
                last_successful_move=_z((), I16), error_flags=_z((), U32), faint_queue=_z(FAINTQ, I8, -1),
                faint_queue_len=_z((), I8), speed_order=jnp.arange(4, dtype=I8),
                faint_src=_z(FAINTQ, I8, -1))
    sides = Sides(brought_sheet_idx=_z((2, 4), I8, -1), ps_order=jnp.tile(jnp.arange(4, dtype=I8), (2, 1)),
                  active=_z((2, 2), I8, -1), pokemon_left=_z(2, I8, 6), total_fainted=_z(2, I8),
                  fainted_this_turn=_z(2, bool), fainted_last_turn=_z(2, bool), mega_used=_z(2, bool),
                  side_cond_bits=_z(2, U32), side_cond_state=_z((2, NSC, 4), I16), slot_cond_bits=_z((2, 2), U32),
                  side_cond_ext=_z((2, NSC), I8), side_cond_src=_z((2, NSC), I8, -1),
                  slot_cond_state=_z((2, 2, NSL, 6), I16), mh_pend=_z((2, 7), I16), mh_pos=_z((2, 7), I8))
    field = Field(weather=_z((), I16), weather_state=_z(3, I16), terrain=_z((), I16), terrain_state=_z(3, I16),
                  pw_bits=_z((), U32), pw_state=_z((NPW, 3), I16), dur_ext=_z(2, I8), dur_src=_z(2, I8, -1))
    return State(meta=meta, team=team, sides=sides, mons=empty_mons(), field=field, queue=empty_queue(),
                 scratch=empty_scratch(), events=Events(buf=_z((NE, 8), I16), count=_z((), I32), step_start=_z((), I32),
                                                       last_move=_z((), I32, -1), alias=_z(8, I8, -1),
                                                       fin=_z((), I32), rev=pack_revealed(empty_revealed())),
                 exec=empty_exec())
