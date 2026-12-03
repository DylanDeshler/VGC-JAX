"""Move execution (04 §7): runMove -> useMove -> trySpreadMoveHit -> Champions hit loop -> spreadMoveHit.

Core-stage scope (M2.5): data-driven moves only. Hook points are marked `HOOK(Hn)` and are identities until M3.
Per-target work runs over the 3 target slots of a move (`targets` refs, -1 = none) in PS target order.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from vgcjax.battle import common as C
from vgcjax.battle import damage as D
from vgcjax.battle import events as EV
from vgcjax.battle import faint as F
from vgcjax.battle import results as RS
from vgcjax.battle import state as S
from vgcjax.battle.util import mget, mset, mset_many, side_of
from vgcjax.core import rng as R
from vgcjax.core import typechart as TC
from vgcjax.data import ids
from vgcjax.effects import batch_damaging as BD
from vgcjax.effects import conditions as CO
from vgcjax.effects import hooks as H
from vgcjax.effects import modifiers as MOD
from vgcjax.effects import sideconds as SC
from vgcjax.effects import terrain as TR
from vgcjax.effects import weather as WE

I8, I16, I32 = jnp.int8, jnp.int16, jnp.int32
T = ids
SINGLE_TARGET = (T.TARGET_NORMAL, T.TARGET_ANY, T.TARGET_ADJACENTFOE, T.TARGET_ADJACENTALLY, T.TARGET_RANDOMNORMAL,
                 T.TARGET_ADJACENTALLYORSELF)
MULTIHIT_TABLE = jnp.array([2] * 7 + [3] * 7 + [4] * 3 + [5] * 3, I32)  # ch/scripts.ts:439
NT = 3


def scrappy_ignores(st, u, mtype):
    """Scrappy's move.ignoreImmunity['Normal' / 'Fighting'] (data/abilities.ts scrappy.onModifyMove)."""
    return (mget(st.mons.ability, u) == opt_id("ABILITY_SCRAPPY")) & (
        (mtype == ids.TYPE_NORMAL) | (mtype == ids.TYPE_FIGHTING))


def opt_id(name: str) -> int:
    """Id constant for an entity that may be outside the format's pool (-999 never matches)."""
    return getattr(ids, name, -999)


def _in(x, vals):
    out = jnp.zeros(jnp.shape(x), bool)
    for v in vals:
        out = out | (x == v)
    return out


def multi_target_moves() -> frozenset:
    """MoveIds that can have a second target slot (targets[1:]): allAdjacent / allAdjacentFoes / allies, smartTarget
    (Dragon Darts) and Expanding Force (onModifyMove -> allAdjacentFoes). Every other move's targets[1:] are -1, so
    the per-target call sites for j > 0 trace only these moves' handlers (compile size; no behaviour change)."""
    if not _MULTI:
        from vgcjax.core.dex import load_tables_np
        t = load_tables_np()
        multi = (T.TARGET_ALLADJACENT, T.TARGET_ALLADJACENTFOES, T.TARGET_ALLIES)
        _MULTI.append(frozenset(m for m in range(1, len(ids.MOVES)) if int(t["move_target"][m]) in multi or
                                int(t["move_smart_target"][m]) == 1 or m == opt_id("MOVE_EXPANDINGFORCE")))
    return _MULTI[0]


_MULTI: list = []


def mflag(dex, move, flag):
    w, b = flag
    return ((dex.move_flags[move, w] >> b) & 1) == 1


# ------------------------------------------------------------------ positions (TL §9)
def position(st, ref):
    """Slot index of an active-slot occupant (incl. fainted), else -1."""
    s = side_of(ref)
    b = jnp.asarray(ref, I32) % 4
    row = st.sides.active[s].astype(I32)
    return jnp.where(row[0] == b, 0, jnp.where(row[1] == b, 1, -1))


def at_loc(st, u, loc):
    """PS: sim/pokemon.ts:791-799 getAtLoc (may return a fainted mon); -1 if none."""
    us = side_of(u)
    loc = jnp.asarray(loc, I32)
    side = jnp.where(loc < 0, us, 1 - us)
    slot = jnp.abs(loc) - 1
    ok = (loc != 0) & (slot >= 0) & (slot < 2)
    b = st.sides.active[side, jnp.clip(slot, 0, 1)].astype(I32)
    return jnp.where(ok & (b >= 0), side * 4 + b, -1)


def valid_target_loc(st, u, loc, ttype):
    """PS: sim/battle.ts:2415-2447 validTargetLoc (doubles)."""
    loc = jnp.asarray(loc, I32)
    src = -(position(st, u) + 1)
    is_self = src == loc
    is_foe = loc > 0
    across = -(3 - loc)
    adj = jnp.where(loc > 0, jnp.abs(across - src) <= 1, jnp.abs(loc - src) == 1)
    out = jnp.where(_in(ttype, (T.TARGET_RANDOMNORMAL, T.TARGET_SCRIPTED, T.TARGET_NORMAL)), adj,
          jnp.where(ttype == T.TARGET_ADJACENTALLY, adj & ~is_foe,
          jnp.where(ttype == T.TARGET_ADJACENTALLYORSELF, (adj & ~is_foe) | is_self,
          jnp.where(ttype == T.TARGET_ADJACENTFOE, adj & is_foe,
          jnp.where(ttype == T.TARGET_ANY, ~is_self, False)))))
    return (loc == 0) | ((jnp.abs(loc) <= 2) & out)


def living_foes(st, u):
    """foe refs in slot order with validity (alive)."""
    fs = 1 - side_of(u)
    refs, ok = [], []
    for slot in range(2):
        b = st.sides.active[fs, slot].astype(I32)
        r = jnp.where(b >= 0, fs * 4 + b, -1)
        refs.append(r)
        ok.append((b >= 0) & (mget(st.mons.hp, r) > 0))
    return jnp.stack(refs), jnp.stack(ok)


def living_ally(st, u):
    """The adjacent living ally (not u) or -1."""
    us = side_of(u)
    p = position(st, u)
    b = st.sides.active[us, jnp.clip(1 - p, 0, 1)].astype(I32)
    r = jnp.where((b >= 0) & (p >= 0), us * 4 + b, -1)
    return jnp.where((r >= 0) & (mget(st.mons.hp, r) > 0) & ~mget(st.mons.fainted, r), r, -1)


def get_random_target(st, dex, rng, u, move, phase, on, tt=None, resolve=False):
    """PS: sim/battle.ts:2506-2538 getRandomTarget. Spread / side targets only make a nominal (don't-care) draw,
    which the engine does not make (contract §6). `tt`: the target type when the caller's ActiveMove changed it
    (resolveAction's [C] Curse 'self'). `resolve` (static): a resolveAction draw, whose randomNormal pick is
    RANDOM_TARGET_NOEFFECT (never compared; forced by the harness: it is originalTarget for a tracksTarget user) and is
    drawn quietly. Returns (ref | -1, rng)."""
    tt = dex.move_target[move] if tt is None else tt
    selfish = _in(tt, (T.TARGET_SELF, T.TARGET_ALL, T.TARGET_ALLYSIDE, T.TARGET_ALLYTEAM, T.TARGET_ADJACENTALLYORSELF))
    ally = living_ally(st, u)
    refs, ok = living_foes(st, u)
    from vgcjax.effects import batch_md as BMD      # [C] scripts.ts:124-133: foes.filter(!volatiles['commanding'])
    ok_any = ok
    ok = ok & ~BMD.is_commanding(st, refs)
    single = _in(tt, SINGLE_TARGET)
    if resolve:                                     # NOEFFECT: drawn quietly with the nominal ones below
        single = single & (tt != T.TARGET_RANDOMNORMAL)
    key = C.dkey(st, ids.DK_RANDOM_TARGET, actor=u, subject=C.eff_move(move), ord=phase)
    on = jnp.asarray(on)
    # adjacentAlly: sample(adjacentAllies) (one ally at most in doubles -> degenerate, no draw)
    pick, rng = R.sample_ref(rng, key, refs, ok, active=on & ~selfish & (tt != T.TARGET_ADJACENTALLY) & single)
    # spread / side targets: the nominal (don't-care) randomFoe draw, consumed when PS's value is forced (ADR-108:
    # it sets lastMoveTargetLoc), else the first living foe; never logged or compared
    npick, rng = R.sample_ref(rng, key, refs, ok, active=on & ~selfish & (tt != T.TARGET_ADJACENTALLY) & ~single,
                              quiet=True)
    foe_pick = jnp.where(jnp.any(ok_any), jnp.where(single, pick, npick), refs[0])
    out = jnp.where(selfish, u, jnp.where(tt == T.TARGET_ADJACENTALLY, ally, foe_pick))
    return out, rng


def get_target(st, dex, rng, u, move, loc, orig, on):
    """PS: sim/battle.ts:2453-2504 getTarget ([C] data/mods/champions/scripts.ts:45-96: a commanding target counts
    as absent, like a fainted one). Returns (ref | -1, rng)."""
    from vgcjax.effects import batch_md as BMD
    tt = dex.move_target[move]
    m = st.mons
    tracks = (dex.move_tracks_target[move] == 1) | _in(mget(m.ability, u), (opt_id('ABILITY_STALWART'), opt_id('ABILITY_PROPELLERTAIL')))
    orig_ok = (jnp.asarray(orig) >= 0) & mget(m.is_active, orig) & ~BMD.is_commanding(st, orig)
    smart = dex.move_smart_target[move] == 1
    cur = at_loc(st, u, loc)
    cur_cmd = (cur >= 0) & BMD.is_commanding(st, cur)
    cur_alive = (cur >= 0) & ~mget(m.fainted, cur) & ~cur_cmd
    self_loc = -(position(st, u) + 1)
    # PS :2474-2479: ... && !pokemon.volatiles['twoturnmove'] (iceball / rollout: not in Reg M-C): a charged move
    # whose stored ally slot became the user's own (Ally Switch) falls through to validTargetLoc -> random target
    in_twoturn = CO.has_volatile(st, u, CO.cid("twoturnmove")) if "twoturnmove" in ids.CONDITIONS else False
    own_slot_fail = _in(tt, (T.TARGET_ADJACENTALLY, T.TARGET_ANY, T.TARGET_NORMAL)) & (jnp.asarray(loc) == self_loc) & \
        ~in_twoturn
    futuremove = mflag(dex, move, T.MF_FUTUREMOVE)
    valid = (tt != T.TARGET_RANDOMNORMAL) & valid_target_loc(st, u, loc, tt)
    tgt_fainted = ((cur >= 0) & mget(m.fainted, cur)) | cur_cmd
    tgt_ally = (cur >= 0) & (side_of(cur) == side_of(u))
    need_random = ~(tracks & orig_ok)
    need_random = need_random & ~(smart & cur_alive)
    need_random = need_random & ~(~smart & own_slot_fail)
    direct = ~smart & ~own_slot_fail & valid & ((tgt_fainted & tgt_ally) | cur_alive)
    need_random = need_random & ~direct
    rnd, rng = get_random_target(st, dex, rng, u, move, 1, jnp.asarray(on) & need_random)
    direct_ref = jnp.where(tgt_fainted & tgt_ally, jnp.where(tt == T.TARGET_ADJACENTALLYORSELF, u, cur), cur)
    out = jnp.where(tracks & orig_ok, orig,
          jnp.where(smart, jnp.where(cur_alive, cur, rnd),
          jnp.where(own_slot_fail, jnp.where(futuremove, u, -1),
          jnp.where(direct, direct_ref, rnd))))
    return out, rng


def get_move_targets(st, dex, rng, u, move, target, on, mtype=None):
    """PS: sim/pokemon.ts:812-877 getMoveTargets. Returns (refs[3], smart_still, rng); refs -1 = no target."""
    from vgcjax.effects import move_callbacks as MC
    tt = MC.move_target(st, dex, u, move)                       # after ModifyMove (Expanding Force)
    m = st.mons
    foes, fok = living_foes(st, u)
    ally = living_ally(st, u)
    none = jnp.full(NT, -1, I32)
    # allAdjacent: ally first, then foes; allAdjacentFoes: foes
    def pack(cands, oks):
        out = none
        n = jnp.int32(0)
        for c, ok in zip(cands, oks):
            out = out.at[jnp.clip(n, 0, NT - 1)].set(jnp.where(ok, c, out[jnp.clip(n, 0, NT - 1)]))
            n = n + ok.astype(I32)
        return out
    t_adj = pack([ally, foes[0], foes[1]], [ally >= 0, fok[0], fok[1]])
    t_adjfoes = pack([foes[0], foes[1]], [fok[0], fok[1]])
    us = side_of(u)
    own = []
    for slot in range(2):
        b = st.sides.active[us, slot].astype(I32)
        r = jnp.where(b >= 0, us * 4 + b, -1)
        own.append((r, (r >= 0) & (mget(m.hp, r) > 0)))
    t_allies = pack([own[0][0], own[1][0]], [own[0][1], own[1][1]])
    # single target
    t = jnp.asarray(target, I32)
    retarget = (t < 0) | (mget(m.fainted, t) & (side_of(t) != us))
    rnd, rng = get_random_target(st, dex, rng, u, move, 2, jnp.asarray(on) & retarget & _in(tt, SINGLE_TARGET + (
        T.TARGET_SCRIPTED,)))
    t2 = jnp.where(retarget, rnd, t)
    # priorityEvent('RedirectTarget') (activePerHalf > 1, not tracksTarget): Follow Me / Rage Powder; a redirect clears
    # smartTarget and retargets the move line (effects/disables.py)
    from vgcjax.effects import disables as DS
    single_tt = _in(tt, SINGLE_TARGET)
    from vgcjax.effects import batch7a as B7A                 # tracksTarget incl. Stalwart / Propeller Tail onModifyMove
    t_red, red, st = DS.redirect_target(st, dex, u, move, t2, jnp.asarray(on) & single_tt & (t2 >= 0) &
                                        ~B7A.tracks(st, dex, u, move), mtype=mtype)
    red = red & (t_red != t2)
    t2 = t_red
    # Counter / Mirror Coat condition onRedirectTarget (priority -1, after the above): getAtSlot(slot)
    from vgcjax.effects import batch7c as B7C
    t2, red_c = B7C.counter_redirect(st, u, move, t2, jnp.asarray(on) & (tt == T.TARGET_SCRIPTED))
    red = red | red_c
    smart = (dex.move_smart_target[move] == 1) & ~red
    tally = jnp.where(t2 >= 0, living_ally(st, t2), -1)
    smart_two = smart & (tally >= 0) & (tally != u) & (mget(m.hp, t2) > 0)
    smart_ally_only = smart & ~smart_two & (tally >= 0) & (tally != u) & (mget(m.hp, t2) <= 0)
    single = jnp.where(smart_two, none.at[0].set(t2).at[1].set(tally),
                       jnp.where(smart_ally_only, none.at[0].set(tally), none.at[0].set(t2)))
    first = single[0]
    dead = (first < 0) | (mget(m.fainted, first) & ~mflag(dex, move, T.MF_FUTUREMOVE))
    single = jnp.where(dead, none, single)
    # foeSide: targets = foes(true) (fainted actives included), the side move hits targets[0]'s side
    fs = 1 - us
    fb = st.sides.active[fs].astype(I32)
    f0 = jnp.where(fb[0] >= 0, fs * 4 + jnp.maximum(fb[0], 0), jnp.where(fb[1] >= 0, fs * 4 + jnp.maximum(fb[1], 0), -1))
    single = jnp.where((tt == T.TARGET_FOESIDE) & (single[0] < 0), none.at[0].set(f0), single)
    out = jnp.where(tt == T.TARGET_ALLADJACENT, t_adj,
          jnp.where(tt == T.TARGET_ALLADJACENTFOES, t_adjfoes,
          jnp.where(tt == T.TARGET_ALLIES, t_allies, single)))
    return out, smart_two, rng, jnp.where(red, t2, -1), st


# ------------------------------------------------------------------ boosts (PS: sim/battle.ts:2037-2106)
def boost_math(cur, d, go, order=None, primary=False):
    """Pure core of battle.boost over leading dims: cur, d i32[..., 7], go bool[...]. Returns (new [..., 7],
    capped [..., 7] (zero where not go), msgs). msgs = (on, stat, amount, flags) [..., 7] in the boosts dict's key order (`order`, default
    canonical): one -boost/-unboost per key with the applied amount; a zero change is shown only for primary effects
    (not isSecondary / isSelf). PS :2053-2095."""
    capped = jnp.where((d != 0) & jnp.asarray(go)[..., None], jnp.clip(cur + d, -6, 6) - cur, 0)   # 0 when not go
    order = jnp.arange(7) if order is None else jnp.asarray(order, I32)
    d_o, c_o, cur_o = (jnp.take(x, order, axis=-1) for x in (d, capped, cur))
    on = jnp.asarray(go)[..., None] & (d_o != 0) & ((c_o != 0) | primary)
    flags = jnp.where((d_o < 0) | (cur_o + c_o == -6), EV.F_UNBOOST, 0)
    return cur + capped, capped, (on, jnp.broadcast_to(order, on.shape), jnp.abs(c_o), flags)


class _Recs:
    """Ordered record pieces for one EV.emit_many call: each add() is a block of m records (fields scalar or [m])."""

    def __init__(self):
        self.parts = []

    def add(self, on, kind, actor=-1, target=-1, move=0, v1=0, v2=0, flags=0):
        self.parts.append((on, kind, actor, target, move, v1, v2, flags))

    def add_grid(self, cols):
        """cols: list of field tuples, each field scalar or [7]; records interleaved per stat k (k-major)."""
        self.parts.append(("grid", cols))

    def emit(self, st, mask):
        fields = [[] for _ in range(8)]
        for part in self.parts:
            if part[0] == "grid":
                cols = part[1]
                for f in range(8):
                    vs = [jnp.broadcast_to(jnp.asarray(c[f]), (7,)) for c in cols]
                    fields[f].append(jnp.stack(vs, axis=1).reshape(-1))            # [7 * len(cols)], k-major
            else:
                m = max(int(np.shape(x)[0]) if np.ndim(x) else 1 for x in part)
                for f in range(8):
                    fields[f].append(jnp.broadcast_to(jnp.asarray(part[f]), (m,)))
        cat = [jnp.concatenate([jnp.asarray(x).astype(jnp.int32) if f > 0 else jnp.asarray(x) for x in fields[f]])
               for f in range(8)]
        return EV.emit_many(st, cat[0] & mask, *cat[1:])


def emit_boost(st, msgs, actor, idx=(), mask=True):
    """Emit the -boost/-unboost records of one boost application (msgs from boost_math / boost_v, indexed by `idx`);
    boost_v's TryBoost messages and Guard Dog's nested boost come first. `mask` gates every record (a caller emitting
    one shared boost's messages in several places). All records go out in one EV.emit_many call, in exactly the
    order of the sequential emits they replace."""
    mask = jnp.asarray(mask)
    R = _Recs()
    on, stat, amt, flags = (x[idx] for x in msgs[:4])
    if len(msgs) == 5:
        from vgcjax.effects.abilities import aeff
        pre = msgs[4]
        if "mir" in pre:                 # Mirror Armor: per bounced stat, '-ability' then the source's nested boost
            mm, live = pre["mir"][idx], pre["mir_live"][idx]
            nm = pre["mir_msgs"]
            npre, s_ref = nm[4], pre["mir_src"]
            n_on, n_stat, n_amt, n_fl = (x[0] for x in nm[:4])
            nr_on, nr_amt, nr_stat, nr_eff = (npre["react_on"][0], npre["react_amt"][0], npre["react_stat"][0],
                                              npre["react_eff"][0])
            hit = live & mm[jnp.clip(n_stat, 0, 6)]                                            # [7]
            hi = hit.astype(I32)
            first = hit & ((jnp.cumsum(hi) - hi) == 0)                                         # the first hit
            R.add_grid([(hit, EV.EV_ABILITY, actor, -1, aeff("mirrorarmor"), 0, 0, 0),
                        (first & npre["fail"][0], EV.EV_FAIL, s_ref, -1, 0, npre["fail_ab"][0], npre["fail_stat"][0],
                         EV.F_FAIL_UNBOOST),
                        (first & npre["block"][0], EV.EV_BLOCK, s_ref, npre["block_of"][0], aeff("flowerveil"), 0, 0,
                         0),
                        (hit & n_on, EV.EV_BOOST, s_ref, -1, 0, n_stat, n_amt, n_fl),
                        (hit & nr_on & (nr_amt > 0), EV.EV_ABILITY, s_ref, -1, nr_eff, 0, 0, EV.F_BOOST),
                        (hit & nr_on, EV.EV_BOOST, s_ref, -1, 0, nr_stat, nr_amt, 0)])
        # boost_v's TryBoost messages (ability_blocks.emit_try_boost)
        R.add(pre["fail"][idx], EV.EV_FAIL, actor, -1, 0, pre["fail_ab"][idx], pre["fail_stat"][idx],
              EV.F_FAIL_UNBOOST)
        R.add(pre["block"][idx], EV.EV_BLOCK, actor, pre["block_of"][idx], aeff("flowerveil"))
        # an ability's nested isSelf boost: '-ability' only with a change, the '-boost' line even at +6 (PS :2070-2093)
        g, ga = pre["guard"][idx], pre["guard_amt"][idx]
        R.add(g & (ga > 0), EV.EV_ABILITY, actor, -1, aeff("guarddog"), 0, 0, EV.F_BOOST)
        R.add(g, EV.EV_BOOST, actor, -1, 0, 0, ga)
        ab_on, ab_eff = pre["ab_on"][idx], pre["ab_eff"][idx]
        r_on, r_amt, r_stat, r_eff = (pre["react_on"][idx], pre["react_amt"][idx], pre["react_stat"][idx],
                                      pre["react_eff"][idx])
        # an ability effect (not isSecondary): '-ability' X Name 'boost' before its first actual change (PS :2085)
        cand = ab_on & on & (amt > 0)
        ci = cand.astype(I32)
        line = cand & ((jnp.cumsum(ci) - ci) == 0)
        R.add_grid([(line, EV.EV_ABILITY, actor, -1, ab_eff, 0, 0, EV.F_BOOST),
                    (on, EV.EV_BOOST, actor, -1, 0, stat, amt, flags),
                    # AfterEachBoost: Defiant / Competitive's nested isSelf boost
                    (r_on & (r_amt > 0), EV.EV_ABILITY, actor, -1, r_eff, 0, 0, EV.F_BOOST),
                    (r_on, EV.EV_BOOST, actor, -1, 0, r_stat, r_amt, 0)])
        # AfterBoost: Rattled after Intimidate
        ra, rn = pre["rattle_amt"][idx], pre["rattle_on"][idx]
        R.add(rn & (ra > 0), EV.EV_ABILITY, actor, -1, pre["rattle_eff"], 0, 0, EV.F_BOOST)
        R.add(rn & (ra > 0), EV.EV_BOOST, actor, -1, 0, 4, ra)
    else:
        R.add(on, EV.EV_BOOST, actor, -1, 0, stat, amt, flags)
        return R.emit(st, True)        # as before: the plain (boost_math) messages ignore `mask`
    return R.emit(st, mask)


def boost_v(st, targets, deltas7, on, order=None, primary=False, source=-1, effect=-1, has_secondaries=False,
            ab_msg=None, simple=False, _nested=False):
    """battle.boost on distinct refs targets [T] at once, with TryBoost (effects/ability_blocks.py; ChangeBoost /
    AfterEachBoost: M4). Returns (st, result (tags [T], vals [T]), msgs); messages are not emitted (callers interleave
    them)."""
    m = st.mons
    targets = jnp.asarray(targets, I32)
    T = targets.shape[0]
    hp = mget(m.hp, targets)
    active = mget(m.is_active, targets)
    foe_left = st.sides.pokemon_left[1 - side_of(jnp.clip(targets, 0, 7))] > 0
    cur = mget(m.boosts, targets).astype(I32)
    d = jnp.broadcast_to(jnp.asarray(deltas7, I32), (T, 7))
    # runEvent('ChangeBoost'): Contrary inverts every delta (no Z-Power in Reg M-C)
    contrary = mget(m.ability, jnp.clip(targets, 0, 7)) == opt_id("ABILITY_CONTRARY")
    d = jnp.where(contrary[:, None], -d, d)
    from vgcjax.effects import batch7c as B7C                    # ChangeBoost: Simple doubles every delta
    d = B7C.simple_double(st, targets, d)
    go = jnp.asarray(on) & (targets >= 0) & (hp > 0) & active & foe_left
    from vgcjax.effects import ability_blocks as AXB
    capped0 = jnp.where((d != 0) & go[:, None], jnp.clip(cur + d, -6, 6) - cur, 0)
    # `simple` (static, the caller's guarantee): the boost is self-sourced or has no negative delta, and its effect
    # is not Intimidate. Every TryBoost handler then declines (they need a drop from another Pokemon or Intimidate),
    # as do Defiant / Competitive (a foe's drop) and Rattled (Intimidate), so none is compiled (ADR-107)
    if simple:
        z = jnp.zeros(T, bool)
        pre = dict(fail=z, fail_stat=jnp.full(T, -1, I32), fail_ab=jnp.zeros(T, I32), block=z,
                   block_of=jnp.full(T, -1, I32), guard=z, deleted=jnp.zeros((T, 7), bool))
    else:
        _, pre = AXB.try_boost(st, targets, capped0, source, effect, has_secondaries, go)
    # Mirror Armor onTryBoost (data/abilities.ts mirrorarmor): a drop from another mon (not itself Mirror Armor's
    # bounce) on a stat above -6 is deleted and, if the source has hp, bounced: '-ability' target 'Mirror Armor', then
    # boost({stat: amount}, source, target, Mirror Armor, isSecondary) per stat (nested below, after this boost)
    from vgcjax.effects.abilities import aeff as _aeff, aid as _aid
    mir_on = (_aid("mirrorarmor") > 0) and not simple and not _nested
    if mir_on:
        msrc = jnp.broadcast_to(jnp.asarray(source, I32), (T,))          # per-target sources (DamagingHit boosts)
        ma = go & (mget(m.ability, jnp.clip(targets, 0, 7)) == _aid("mirrorarmor")) & (msrc >= 0) & \
            (msrc != targets) & (jnp.asarray(effect, I32) != _aeff("mirrorarmor"))
        mir = ma[:, None] & (capped0 < 0)
        pre["deleted"] = pre["deleted"] | mir
    d = jnp.where(pre["deleted"], 0, d)                        # deleted keys: no change, no message
    new, capped, msgs = boost_math(cur, d, go, order, primary)
    # Guard Dog: boost({atk: 1}, target, target, null, false, isSelf) inside TryBoost, before the rest
    g_amt = jnp.where(pre["guard"], jnp.clip(new[:, 0] + 1, -6, 6) - new[:, 0], 0)
    new = new.at[:, 0].add(g_amt)
    pre["guard_amt"] = g_amt
    pre["ab_on"] = jnp.full(T, ab_msg is not None)
    pre["ab_eff"] = jnp.broadcast_to(jnp.asarray(-1 if ab_msg is None else ab_msg, I32), (T,))
    # AfterEachBoost (Defiant +2 Atk / Competitive +2 SpA) after each lowered stat from a non-ally source, in key order
    from vgcjax.effects.abilities import aeff, aid
    ab_t = mget(m.ability, jnp.clip(targets, 0, 7))
    src = jnp.asarray(source, I32)
    foe_src = (src >= 0) & (side_of(jnp.clip(src, 0, 7)) != side_of(jnp.clip(targets, 0, 7)))
    dfn = (ab_t == aid("defiant")) if aid("defiant") > 0 else jnp.zeros(T, bool)
    cmp = (ab_t == aid("competitive")) if aid("competitive") > 0 else jnp.zeros(T, bool)
    react = go & foe_src & (dfn | cmp) & (not simple)
    rstat = jnp.where(cmp, 2, 0)
    on_m, stat_m, amt_m, _ = msgs[:4]
    val = jnp.take_along_axis(cur, rstat[:, None], 1)[:, 0]
    r_on, r_amt = [], []
    for k in range(7):
        sk = stat_m[:, k]
        ck = jnp.take_along_axis(capped, sk[:, None], 1)[:, 0]
        val = jnp.where(sk == rstat, jnp.clip(val + ck, -6, 6), val)
        trig = react & on_m[:, k] & (ck < 0)
        a = jnp.where(trig, jnp.clip(val + 2, -6, 6) - val, 0)
        val = val + a
        r_on.append(trig)
        r_amt.append(a)
    pre["react_on"], pre["react_amt"], pre["react_stat"] = jnp.stack(r_on, 1), jnp.stack(r_amt, 1), rstat
    pre["react_eff"] = jnp.where(cmp, aeff("competitive"), aeff("defiant"))
    any_r = jnp.any(pre["react_on"], axis=1)
    new = jnp.where(any_r[:, None], new.at[jnp.arange(T), rstat].set(val), new)
    # AfterBoost: Rattled (Intimidate lowered Atk -> +1 Spe)
    intim = jnp.asarray(effect, I32) == aeff("intimidate") if aid("intimidate") > 0 else jnp.zeros((), bool)
    rat = go & intim & (capped[:, 0] != 0) & ((ab_t == aid("rattled")) if aid("rattled") > 0 else False)
    ra = jnp.where(rat, jnp.clip(new[:, 4] + 1, -6, 6) - new[:, 4], 0)
    new = new.at[:, 4].add(ra)
    pre["rattle_on"], pre["rattle_amt"], pre["rattle_eff"] = rat, ra, aeff("rattled")
    msgs = tuple(msgs) + (pre,)
    success = jnp.any(capped != 0, axis=-1)
    m = m.replace(boosts=mset_many(m.boosts, targets, new, go),
                  stats_raised_this_turn=mset_many(m.stats_raised_this_turn, targets, True,
                                                   go & ((success & jnp.any(capped > 0, axis=-1)) | (g_amt > 0) |
                                                         jnp.any(pre["react_amt"] > 0, axis=1) | (ra > 0))),
                  stats_lowered_this_turn=mset_many(m.stats_lowered_this_turn, targets, True,
                                                    go & success & jnp.any(capped < 0, axis=-1)))
    r = RS.where(hp <= 0, RS.R(RS.NUM, 0), RS.where(~active | ~foe_left, RS.R(RS.BOOL, 0),
                                                    RS.where(success, RS.R(RS.BOOL, 1), RS.R(RS.NULL))))
    st = st.replace(mons=m)
    # AfterBoost: a foe's Mirror Herb onFoeAfterBoost collects the positive keys (Reg M-D; with the nested Guard Dog /
    # Defiant / Competitive / Rattled boosts, each its own AfterBoost)
    from vgcjax.effects import batch_md as BMD
    if BMD.FOEB:
        # each nested boost is its own AfterBoost: positive parts are added per boost, never netted against the
        # main boost (Intimidate -1 then Defiant +2 copies +2)
        amts = jnp.maximum(capped, 0).at[:, 0].add(jnp.maximum(g_amt, 0)) \
            .at[jnp.arange(T), rstat].add(jnp.sum(jnp.maximum(pre["react_amt"], 0), axis=1)).at[:, 4].add(jnp.maximum(ra, 0))
        st = BMD.mirror_herb_foe_after_boost(st, targets, amts, order, effect, go)
    if mir_on:
        # one bouncing target per boost and, for a multi-stat bounce, no TryBoost message on the source: the nested
        # boosts are then exactly PS's per-stat calls (other cases raise ERR_UNSUPPORTED_EFFECT)
        from vgcjax.battle import errors as E
        from vgcjax.battle.util import or_flag
        rows = jnp.any(mir, axis=1)
        jm = jnp.argmax(rows)
        mrow = mir[jm]
        s_ref = jnp.clip(msrc[jm], 0, 7)
        live = jnp.any(mrow) & (mget(st.mons.hp, s_ref) > 0)
        st, _, nmsgs = boost_v(st, s_ref[None], jnp.where(mrow, capped0[jm], 0)[None], live[None], order=order,
                               primary=True, source=targets[jm], effect=_aeff("mirrorarmor"), _nested=True)
        npre = nmsgs[4]
        multi = jnp.sum(mrow.astype(I32)) > 1
        st = or_flag(st, E.ERR_UNSUPPORTED_EFFECT, (jnp.sum(rows.astype(I32)) > 1) |
                     (live & multi & (npre["fail"][0] | npre["block"][0])))
        pre["mir"] = mir & (jnp.arange(T) == jm)[:, None]
        pre["mir_live"] = jnp.broadcast_to(live, (T,))
        pre["mir_msgs"] = nmsgs
        pre["mir_src"] = s_ref
        msgs = msgs[:4] + (pre,)
    return st, r, msgs


def boost(st, target, deltas7, on, order=None, primary=False, source=-1, effect=-1, has_secondaries=False,
          ab_msg=None, simple=False):
    """battle.boost on one target, messages emitted. `ab_msg`: the ability effect of a non-secondary boost (its
    '-ability' X Name 'boost' line). Returns (st, result)."""
    t = jnp.asarray(target, I32)[None]
    st, r, msgs = boost_v(st, t, jnp.asarray(deltas7)[None], jnp.asarray(on)[None], order, primary, source, effect,
                          has_secondaries, ab_msg, simple)
    st = emit_boost(st, msgs, t[0], 0)
    return st, (r[0][0], r[1][0])


def battle_heal(st, target, amount, on, drain_of=None, big_root=False):
    """PS: sim/battle.ts heal(damage, target, ...): (st, result) with result tag NUM (healed) or BOOL false.
    Message (PS :2293-2305): '-heal' target hp, with '[from] drain' '[of] source' for drain. `big_root`: the effect is
    one Big Root's onTryHeal boosts (Strength Sap, drain; effects/batch7b.py)."""
    m = st.mons
    amount = jnp.asarray(amount, I32)
    amount = jnp.where((amount > 0) & (amount <= 1), 1, amount)
    if big_root or drain_of is not None:
        from vgcjax.effects import batch7b as B7B                       # runEvent('TryHeal'): Big Root
        amount = B7B.big_root(st, target, amount)
    hp = mget(m.hp, target)
    ok = jnp.asarray(on) & (amount != 0) & (hp > 0) & mget(m.is_active, target) & (hp < mget(m.maxhp, target))
    ok = ok & ~BD.heal_blocked(st, target)                             # runEvent('TryHeal'): Heal Block -> false
    st, healed = F.heal(st, target, amount, ok)
    st = EV.emit_hp(st, ok, EV.EV_HEAL, target, target=-1 if drain_of is None else drain_of,
                    flags=0 if drain_of is None else EV.F_DRAIN)
    r = RS.where(amount == 0, RS.R(RS.NUM, 0), RS.where(ok, RS.R(RS.NUM, healed), RS.R(RS.BOOL, 0)))
    return st, r


# ------------------------------------------------------------------ accuracy (PS: sim/battle-actions.ts:752-816)
def MC_sf_any(st, dex, u, move):
    from vgcjax.effects import move_callbacks as MC_
    return MC_.sheer_force(st, dex, u, move)[0]


def parental_bond(st, dex, u, move, spread_hit):
    """Parental Bond onPrepareHit (data/abilities.ts parentalbond): not Status, no data multihit, no noparentalbond /
    charge / futuremove flag, not spreadHit -> move.multihit = 2, multihitType 'parentalbond'."""
    a = opt_id("ABILITY_PARENTALBOND")
    if a <= 0:
        return jnp.zeros((), bool)
    excl = mflag(dex, move, T.MF_NOPARENTALBOND) | mflag(dex, move, T.MF_CHARGE) | mflag(dex, move, T.MF_FUTUREMOVE)
    return (mget(st.mons.ability, jnp.clip(u, 0, 7)) == a) & (dex.move_category[move] != T.CAT_STATUS) & \
        (dex.move_multihit[move][0] == 0) & ~excl & ~jnp.asarray(spread_hit) & ~BD.is_beat_up(move)


def unaware(st, u, targets):
    """(user holds Unaware, per-target: a target other than the user holds Unaware) for ModifyBoost (activePokemon /
    activeTarget = the move user / its target)."""
    a = opt_id("ABILITY_UNAWARE")
    if a <= 0:
        return jnp.zeros((), bool), jnp.zeros(jnp.shape(targets), bool)
    m = st.mons
    return (mget(m.ability, jnp.clip(u, 0, 7)) == a), \
        (mget(m.ability, jnp.clip(targets, 0, 7)) == a) & (jnp.asarray(targets) != u) & (jnp.asarray(targets) >= 0)


def no_guard(st, u, targets):
    """No Guard onAnyAccuracy: the user or the target holds it -> accuracy true (runEvent('Accuracy'))."""
    a = opt_id("ABILITY_NOGUARD")
    if a <= 0:
        return jnp.zeros(jnp.shape(targets), bool)
    m = st.mons
    return (mget(m.ability, jnp.clip(u, 0, 7)) == a) | (mget(m.ability, jnp.clip(targets, 0, 7)) == a)


def accuracy_step(st, dex, rng, u, move, targets, tv, on, smart=False, spread=False, acc_base=None, hit_key=0):
    """hitStepAccuracy for all target slots at once (09 J5). Returns (st, ok[3], rng).
    Messages, per target in order: '-immune' target '[ohko]' (PS :768); a miss adds '-miss' user target and marks the
    move line [miss] when not spreadHit (PS :800-806); smartTarget misses are silent."""
    m = st.mons
    acc_base = dex.move_accuracy[move].astype(I32) if acc_base is None else acc_base   # 0 = true
    ohko = dex.move_ohko[move]
    cat = dex.move_category[move]
    tt = dex.move_target[move]
    u_types = mget(m.types, u)
    targets = jnp.asarray(targets, I32)
    live = jnp.asarray(on) & (targets >= 0) & jnp.asarray(tv)
    t_types = mget(m.types, targets)                                              # [3, 2]
    # OHKO: 30 (Sheer Cold 20 for non-Ice users), Sheer Cold fails on Ice targets
    ohko_acc = jnp.where((ohko == 2) & ~jnp.any(u_types == T.TYPE_ICE), 20, 30)
    ohko_immune = (ohko > 0) & (ohko == 2) & jnp.any(t_types == T.TYPE_ICE, axis=-1)
    # runEvent('ModifyAccuracy', target, pokemon, move, accuracy) per non-OHKO target (effects/modifiers.py); a
    # `true` accuracy is not a number, so handlers and the final modify leave it
    numeric = acc_base > 0
    live_acc = live & (ohko == 0)
    per = live_acc.astype(I32)
    ords = st.scratch.mulhook_ord.astype(I32) + jnp.cumsum(per) - per
    ctx = MOD.Ctx(st, dex, tgt=targets, src=jnp.full(NT, u, I32), move=move, mtype=dex.move_type[move].astype(I32),
                  extra=dict(numeric=jnp.broadcast_to(numeric, (NT,))))
    acc_mod, _, rng = MOD.run("ModifyAccuracy", ctx, rng, jnp.full(NT, acc_base, I32), ords, live_acc)
    acc_t = jnp.where(numeric, acc_mod, acc_base)
    # stages: runEvent('ModifyBoost') on the user (a target's Unaware zeroes accuracy) and on the target (the user's
    # Unaware zeroes evasion)
    uw_u, uw_t = unaware(st, u, targets)
    b = jnp.where(uw_t, 0, jnp.clip(mget(m.boosts, u)[5].astype(I32), -6, 6))
    keen = mget(m.ability, u) == opt_id("ABILITY_KEENEYE")            # Keen Eye onModifyMove: ignoreEvasion
    from vgcjax.effects import batch9c as B9C_il                      # Illuminate onModifyMove: ignoreEvasion
    keen = keen | B9C_il.ignores_evasion(st, u)
    eva = jnp.where(uw_u, 0, mget(m.boosts, targets)[:, 6].astype(I32))
    b = jnp.where((dex.move_ignore_evasion[move] == 1) | keen, b, jnp.clip(b - eva, -6, 6))
    staged = jnp.where(b > 0, acc_t * (3 + b) // 3, jnp.where(b < 0, acc_t * 3 // (3 - b), acc_t))
    acc = jnp.where(ohko > 0, ohko_acc, staged)
    from vgcjax.effects import move_callbacks as MC
    from vgcjax.effects import moves_b2 as MB2
    always = ((acc_base == 0) & (ohko == 0)) | ((tt == T.TARGET_SELF) & (cat == T.CAT_STATUS)) | \
        MC.always_hits(st, u, move) | MB2.glaive_rush_target(st, targets) | no_guard(st, u, targets)  # 'Accuracy'
    from vgcjax.effects import batch8a as B8A                     # runEvent('Accuracy'): minimize.onAccuracy
    always = always | B8A.minimize_accuracy(st, dex, move, targets)
    key = C.dkey(st, ids.DK_ACCURACY, actor=u, target=targets, subject=C.eff_move(move), hit=hit_key)
    hit, rng = R.chance_v(rng, key, acc, 100, active=live & ~always & ~ohko_immune)
    st = C.mul_tick(st, jnp.sum((live & (ohko == 0)).astype(I32)))   # runEvent('ModifyAccuracy') per non-OHKO target
    ok = jnp.where(always, True, hit & ~ohko_immune)
    oimm = live & ~always & ohko_immune
    miss = live & ~ok & ~oimm & ~smart
    for j in range(NT):
        st = EV.emit(st, oimm[j], EV.EV_IMMUNE, actor=targets[j], flags=EV.F_OHKO)
        st = EV.attr_last_move(st, miss[j] & ~spread, EV.F_MISS)
        st = EV.emit(st, miss[j], EV.EV_MISS, actor=u, target=targets[j])
    return st, ok, rng


# ------------------------------------------------------------------ getDamage for all targets

def modified_type_bp(st, dex, u, target, move, source_effect=-1):
    """The ActiveMove's type / basePower / accuracy after ModifyType / ModifyMove, as move_begin computes them (also
    used by the damage calculator, vgcjax/agent/calc.py): the move's weather-dependent onModifyType / onModifyMove
    (singleEvents, PS :494-495), Terrain Pulse, Raging Bull, Round's basePowerCallback, runEvent('ModifyType'):
    -ate abilities (onModifyTypePriority -1), Liquid Voice (-1), Electrify (-2). Returns (type, bp, acc)."""
    from vgcjax.effects import batch7c as B7C
    from vgcjax.effects import batch_damaging as BD_
    from vgcjax.effects import batch_utility as BU_
    from vgcjax.effects import move_callbacks as MC
    a_type, a_bp, a_acc = WE.modify_move(st, dex, u, target, move)
    a_type, a_bp = MC.terrain_pulse(st, dex, u, move, a_type, a_bp)
    a_type = BD_.raging_bull_type(st, u, move, a_type)
    a_bp = BU_.round_bp(move, source_effect, a_bp)                       # Round basePowerCallback (sourceEffect)
    ate, ate_t = MC.ate_boosted(st, dex, u, move)
    a_type = jnp.where(ate, ate_t, a_type)
    a_type = jnp.where(mflag(dex, move, T.MF_SOUND) & (mget(st.mons.ability, u) == opt_id("ABILITY_LIQUIDVOICE")),
                       T.TYPE_WATER, a_type)
    a_type = B7C.electrify_type(st, u, move, a_type)
    return a_type, a_bp, a_acc

def get_damage(st, dex, rng, cfg, u, move, targets, spread, hit_no, on, mtype=None, bp=None, subbed=None):
    """PS getDamage for each target slot at once (09 J5): returns (st, (tags[3], vals[3]), rng). Struggle is typeless
    via its onModifyMove. The event chain is damage_parts; the formula is damage.get_damage_core per target."""
    st, rng, P = damage_parts(st, dex, rng, cfg, u, move, targets, spread, hit_no, on, mtype, bp, subbed)
    is_struggle, eff, pdb = P["is_struggle"], P["eff"], P["pdb"]

    def one(ds, db, dt, dmx, dg, dci, cd, r, fm, wm, bpp, ap, dp, sp, bp1, fx1, em, bpx):
        return D.get_damage_core(dex, move, **P["atk"], def_stats5=ds, def_boosts7=db, def_types=dt, def_maxhp=dmx,
                                 def_grounded=dg, def_crit_immune=dci, crit_draw=cd, roll=r, spread=spread,
                                 pbond_hit2=P["pb2"],
                                 canary_crit=cfg.flags.canary_crit_2048, final_m4096=fm, mtype=P["mtype"], bp=bp1,
                                 fixed=fx1, weather_m4096=wm, bp_post=bpp, atk_post=ap, def_post=dp,
                                 stab_post=jnp.where(is_struggle, 4096, sp), no_burn=P["no_burn"],
                                 ignore_immunity=P["scr"], type_mod=em, bypass_protect=bpx)
    dmg, kind, crit = jax.vmap(one)(P["stats_t"], P["boosts_t"], P["def_types"], P["maxhp_t"], P["grounded"],
                                    P["crit_immune"], P["crit_draw"], P["roll"], P["final"], P["wmod"], P["bp_post"],
                                    P["att"], P["dfn"], P["stab_post"], P["bp"], P["fixed"],
                                    jnp.where(is_struggle, 0, eff), pdb)
    # [C] modifyDamage messages (data/mods/champions/scripts.ts:266-284): effectiveness then crit, per target; the
    # caller emits them (emit_damage_msgs) in PS order around the Substitute step
    formula = P["rolls_damage"] & (kind == D.DMG_NUMBER)
    tm = jnp.clip(jnp.where(is_struggle, 0, eff), -6, 6)
    res = RS.where(kind == D.DMG_NUMBER, RS.R(RS.NUM, dmg), RS.where(kind == D.DMG_FALSE, RS.R(RS.BOOL, 0),
                                                                     RS.where(kind == D.DMG_UNDEFINED, RS.R(RS.UNDEF),
                                                                              RS.R(RS.NUM, 0))))
    return st, res, rng, crit, (formula, tm, crit, P["berry_eat"], formula & pdb, u, P["fickle"])


def damage_parts(st, dex, rng, cfg, u, move, targets, spread, hit_no, on, mtype=None, bp=None, subbed=None):
    """getDamage's event chain for each target slot (PS: sim/battle-actions.ts:1639-1762; [C] scripts.ts:196-288):
    everything the formula (damage.get_damage_core) consumes, plus the ModifyAtk / ModifyDef-family modifiers
    ('atk_m4096' / 'def_m4096': the 4096-scale event.modifier of the runEvent fold) that the fast calculator
    (vgcjax/agent/fastcalc.py) re-applies to other stat values. Returns (st, rng, parts dict of [T] arrays)."""
    m = st.mons
    targets = jnp.asarray(targets, I32)
    on = jnp.asarray(on)
    ab_t = mget(m.ability, targets)
    crit_immune = _in(ab_t, (T.ABILITY_BATTLEARMOR, T.ABILITY_SHELLARMOR))   # HOOK(H13) CriticalHit
    # runEvent('ModifyCritRatio', source, target, move, move.critRatio) (PS: sim/battle-actions.ts:1678-1683): Focus
    # Energy / Dragon Cheer (effects/batch_utility.py), then clampIntRange(0, 4)
    from vgcjax.effects import batch_utility as BU
    crit_ratio = jnp.clip(dex.move_crit_ratio[move].astype(I32) + BU.crit_ratio_bonus(st, u), 0, 4)
    will_crit = dex.move_will_crit[move] == 1
    mtype = dex.move_type[move].astype(I32) if mtype is None else mtype
    bp = dex.move_bp[move].astype(I32) if bp is None else bp
    from vgcjax.effects import move_callbacks as MC
    bp = MC.base_power(st, dex, u, move, targets, bp, hit_no)        # basePowerCallback, per target
    fixed = MC.fixed_damage(st, dex, u, move, targets, dex.move_fixed_damage[move].astype(I32))   # damageCallback
    if opt_id("MOVE_FINALGAMBIT") > 0:                       # Final Gambit damageCallback: pokemon.faint() (queued now)
        st = F.faint(st, u, jnp.any(on) & (move == opt_id("MOVE_FINALGAMBIT")))
    ohko = dex.move_ohko[move] > 0
    rolls_damage = on & (bp > 0) & ~ohko & (fixed == 0)
    t_types = mget(m.types, targets)
    grounded = CO.is_grounded(st, targets)
    is_struggle = move == T.MOVE_STRUGGLE
    # Struggle: onModifyMove type '???' (data/moves.ts struggle) -> treat as typeless via a typeless attacker types
    typeless = jnp.array([-1, -1], I8)
    def_types = jnp.where(is_struggle, typeless[None, :], t_types)
    atk = dict(atk_stats5=mget(m.stats, u), atk_boosts7=mget(m.boosts, u),
               atk_types=jnp.where(is_struggle, typeless, mget(m.types, u)), atk_burned=mget(m.status, u) == T.COND_BRN)

    # ModifyDamage chain (runEvent('ModifyDamage', pokemon, target, move); [C] scripts.ts modifyDamage): the screens'
    # onAnyModifyDamage so far (Life Orb / berries / abilities join with items and abilities)
    # MUL runEvents per target reaching the formula: ModifyCritRatio, BasePower, ModifyAtk/SpA, ModifyDef/SpD,
    # ModifySTAB (not for '???'), ModifyDamage (PS :1678-1775, [C] scripts.ts:232-288)
    immune_t = jnp.where(mtype == ids.TYPE_GROUND, ~grounded, jax.vmap(lambda tt: TC.immune(dex, mtype, tt))(t_types))
    scr = scrappy_ignores(st, u, mtype)
    immune_t = immune_t & (dex.move_ignore_immunity[move] != 1) & ~scr & (mtype != ids.TYPE_TYPELESS) & ~is_struggle
    # Disguise onCriticalHit / onEffectiveness: crit vetoed, effectiveness 0 (effects/batch_forme.py)
    from vgcjax.effects import batch_forme as BF
    dsg = BF.disguise_shield(st, dex, u, move, targets, immune_t)
    crit_immune = crit_immune | dsg
    reach = rolls_damage & ~immune_t
    # Gyro Ball's basePowerCallback makes two getStat('spe') calls (ModifySpe) before ModifyCritRatio
    pre = jnp.where(reach & (move == opt_id("MOVE_GYROBALL")), 2, 0)
    per = jnp.where(reach, jnp.where(is_struggle, 5, 6), 0) + pre
    base = st.scratch.mulhook_ord.astype(I32) + jnp.cumsum(per) - per + pre
    dmg_ord = base + jnp.where(is_struggle, 4, 5)                 # ordinal of each target's ModifyDamage call
    st = C.mul_tick(st, jnp.sum(per))
    # runEvent('ModifyCritRatio', source, target, move, move.critRatio) (PS :1678), clamped to [0, 4] (:1683):
    # Super Luck / Scope Lens (effects/batch_passive.py); then randomChance(1, critMult[critRatio]) (:1693-1696)
    uu = jnp.full(NT, u, I32)
    mtype_ev = jnp.where(is_struggle, T.TYPE_TYPELESS, mtype)       # Struggle's onModifyMove type '???'
    ctx = MOD.Ctx(st, dex, tgt=uu, src=targets, move=move, mtype=mtype_ev, extra={})
    cr_t, _, rng = MOD.run("ModifyCritRatio", ctx, rng, jnp.full(NT, crit_ratio, I32), base, reach)
    cr_t = jnp.clip(cr_t, 0, 4)
    ckey = C.dkey(st, ids.DK_CRIT, actor=u, target=targets, subject=C.eff_move(move), hit=hit_no)
    crit_draw, rng = R.chance_v(rng, ckey, 1, D.crit_denominator(cr_t),
                                active=rolls_damage & ~will_crit & (cr_t > 0))
    will_crit_t = jnp.where(will_crit, True, (cr_t > 0) & crit_draw) & ~crit_immune
    rkey = C.dkey(st, ids.DK_DAMAGE_ROLL, actor=u, target=targets, subject=C.eff_move(move), hit=hit_no)
    roll, rng = R.randint_v(rng, rkey, 0, 16, active=rolls_damage)
    wmod = WE.weather_damage_mod(st, dex, u, move, mtype, targets)
    # the MUL events (effects/modifiers.py) in getDamage order (PS :1757-1762): 'Modify' + Atk / SpA by category
    # on the user, 'Modify' + the defensive stat on the target (Foul Play / Body Press only change the stat read)
    stats_t, boosts_t = mget(m.stats, targets), mget(m.boosts, targets)
    # Unaware onAnyModifyBoost (data/abilities.ts unaware): a target holder zeroes the attack-stat boosts (the move
    # user's calculateStat, Foul Play / Body Press included); a user holder zeroes the target's defense boosts
    u_unaware, t_unaware = unaware(st, u, targets)
    # ModifyBoost tests battle.activeTarget: getSpreadDamage sets it per target, but the Substitute handler's getDamage
    # runs with the accuracy loop's last target still in place (data/moves.ts substitute.onTryPrimaryHit)
    is_at = jnp.ones(NT, bool) if subbed is None else (~subbed | (targets == st.exec.act_t))
    att, dfn, off_idx, def_idx = jax.vmap(lambda ds, db, cr, zo, zd: D.raw_stats(
        dex, move, cr, atk["atk_stats5"], atk["atk_boosts7"], ds, db, zo, zd))(
        stats_t, boosts_t, will_crit_t, t_unaware & is_at, jnp.broadcast_to(u_unaware, (NT,)) & (targets != u) & is_at)
    eff = jax.vmap(lambda tt: TC.effectiveness(dex, mtype, tt, freeze_dry=move == opt_id("MOVE_FREEZEDRY")))(t_types)
    eff = jnp.where(dsg, 0, eff)
    from vgcjax.effects import batch8b as B8B                           # Iron Ball onEffectiveness: Ground -> 0
    eff = jnp.where(B8B.iron_ball_neutral(st, targets, mtype), 0, eff)
    from vgcjax.effects import batch9a as B9A                    # Fickle Beam onBasePower: randomChance(3, 10)
    fickle, rng = B9A.fickle_draw(st, rng, u, move, targets, hit_no, reach)
    ctx = MOD.Ctx(st, dex, tgt=uu, src=targets, move=move, mtype=mtype_ev,
                  extra=dict(crit=will_crit_t, type_mod=jnp.where(is_struggle, 0, eff), fickle=fickle))
    bp_post, _, rng = MOD.run("BasePower", ctx, rng, jnp.maximum(bp, 1).astype(I32), base + 1, reach)
    atk_ev = jnp.where(dex.move_category[move] == T.CAT_PHYSICAL, 0, 2)
    att_raw, dfn_raw = att, dfn
    atk_m4096 = jnp.full(NT, 4096, I32)
    def_m4096 = jnp.full(NT, 4096, I32)
    for k, hook in ((0, "ModifyAtk"), (2, "ModifySpA")):
        ctx = MOD.Ctx(st, dex, tgt=uu, src=targets, move=move, mtype=mtype_ev, extra={})
        v, mk, rng = MOD.run(hook, ctx, rng, att, base + 2, reach & (atk_ev == k))
        att = jnp.where(atk_ev == k, v, att)
        atk_m4096 = jnp.where(atk_ev == k, mk, atk_m4096)
    for k, hook in enumerate(STAT_HOOKS):
        ctx = MOD.Ctx(st, dex, tgt=targets, src=uu, move=move, mtype=mtype_ev, extra={})
        v, mk, rng = MOD.run(hook, ctx, rng, dfn, base + 3, reach & (def_idx == k))
        dfn = jnp.where(def_idx == k, v, dfn)
        def_m4096 = jnp.where(def_idx == k, mk, def_m4096)
    u_types = mget(m.types, u)
    stab0 = jnp.where(jnp.any(u_types == mtype) | (dex.move_force_stab[move] == 1), 6144, 4096)
    ctx = MOD.Ctx(st, dex, tgt=uu, src=targets, move=move, mtype=mtype_ev, extra={})
    stab_post, _, rng = MOD.run("ModifySTAB", ctx, rng, jnp.full(NT, stab0, I32), base + 4, reach & ~is_struggle,
                                final=False)
    ctx = MOD.Ctx(st, dex, tgt=uu, src=targets, move=move, mtype=mtype_ev,
                  extra=dict(crit=will_crit_t, type_mod=jnp.where(is_struggle, 0, eff)))
    from vgcjax.effects import berries as B
    berry_eat = B.resist_berry_applies(st, targets, mtype_ev, jnp.where(is_struggle, 0, eff), reach)
    _, final, rng = MOD.run("ModifyDamage", ctx, rng, jnp.ones(NT, I32), dmg_ord, reach)
    guts = mget(m.ability, u) == opt_id("ABILITY_GUTS")
    no_burn = guts | (move == opt_id("MOVE_FACADE"))
    # [C] scripts.ts:208-213: the second Parental Bond hit x0.25 (spread modifier otherwise)
    pb2 = parental_bond(st, dex, u, move, st.exec.spread_hit) & (jnp.asarray(hit_no) > 1)

    pdb = BF.protect_bypassed(st, dex, u, move, targets)        # [C] modifyDamage: Piercing Drill x0.25
    P = dict(atk=atk, stats_t=stats_t, boosts_t=boosts_t, def_types=def_types, maxhp_t=mget(m.maxhp, targets),
             grounded=grounded, crit_immune=crit_immune, crit_draw=crit_draw, roll=roll, final=final, wmod=wmod,
             bp_post=bp_post, att=att, dfn=dfn, stab_post=stab_post, bp=bp, fixed=fixed, eff=eff, pdb=pdb,
             is_struggle=is_struggle, pb2=pb2, mtype=mtype, no_burn=no_burn, scr=scr, rolls_damage=rolls_damage,
             berry_eat=berry_eat, fickle=fickle, att_raw=att_raw, dfn_raw=dfn_raw, atk_m4096=atk_m4096,
             def_m4096=def_m4096, will_crit=will_crit_t, zero_off=t_unaware & is_at,
             zero_def=jnp.broadcast_to(u_unaware, (NT,)) & (targets != u) & is_at, reach=reach)
    return st, rng, P


def emit_damage_msgs(st, msgs, targets, j, on, berry=True):
    """getDamage's per-target messages: '-supereffective' / '-resisted' / '-crit', and a resist berry eaten within
    runEvent('ModifyDamage') (berries skip a substitute hit: data/items.ts <resist berry> hitSub)."""
    from vgcjax.effects import berries as B
    from vgcjax.effects import batch_forme as BF
    formula, tm, crit, berry_eat, pdb, u, fickle = msgs
    from vgcjax.effects import batch9a as B9A                     # Fickle Beam '-activate' (in BasePower)
    st = B9A.fickle_emit(st, u, fickle[j] & on)
    f = formula[j] & on
    st = EV.emit(st, f & (tm[j] > 0), EV.EV_SUPER, actor=targets[j], v1=jnp.minimum(tm[j], 2))
    st = EV.emit(st, f & (tm[j] < 0), EV.EV_RESIST, actor=targets[j], v1=jnp.minimum(-tm[j], 2))
    st = EV.emit(st, f & crit[j], EV.EV_CRIT, actor=targets[j])
    st = B.resist_berry_eat(st, targets[j], berry_eat[j] & on & berry)
    return BF.emit_protect_bypass(st, u, targets[j], pdb[j] & on)      # after runEvent('ModifyDamage')


STAT_HOOKS = ("ModifyAtk", "ModifyDef", "ModifySpA", "ModifySpD")   # statTable order (atk def spa spd)


# ------------------------------------------------------------------ spreadMoveHit (ch/scripts.ts:314-423), core
def spread_move_hit(st, dex, rng, cfg, u, move, targets, tvalid, spread, hit_no, on, side_mode=False):
    """One hit on the current targets (ch/scripts.ts:314-423, core), vectorised over the target slots (09 J5): reads
    are batched gathers, writes one masked select per field (targets are distinct mons), and PS's per-target message
    order is reproduced by emitting afterwards. Returns (st, rng, (tags[3], vals[3]))."""
    on = jnp.asarray(on)
    targets = jnp.asarray(targets, I32)
    tags = jnp.full(NT, RS.BOOL, I32)
    vals = jnp.ones(NT, I32)
    tv = jnp.asarray(tvalid) & on
    u_hp0 = mget(st.mons.hp, u).astype(I32)                            # pokemonOriginalHP ([C] scripts.ts)
    # [C] scripts.ts:327-339: singleEvent('TryHit', move, {}, targets[0], pokemon, move) (TryHitField / TryHitSide
    # for side / field moves: no Reg M-C handler); falsy -> damage [false] (false: '-fail' pokemon, [still])
    em_ = C.eff_move(move)
    th_on = on & ~jnp.asarray(side_mode) & (targets[0] >= 0) & CO.registered_for(ids.HOOK_TRYHIT, em_,
                                                                                  effect_range=CO.MOVE_RANGE)
    hct = H.HookCtx.make(targets[0], u, em_)
    hct, st, rng = CO.single_event(ids.HOOK_TRYHIT, em_, st, dex, rng, hct, th_on, effect_range=CO.MOVE_RANGE)
    th_r = CO.event_result(hct)
    th_bad = th_on & ~RS.truthy(th_r)
    st = EV.emit(st, th_bad & RS.is_false(th_r), EV.EV_FAIL, actor=u)
    st = EV.attr_last_move(st, th_bad & RS.is_false(th_r), EV.F_STILL)
    tags = jnp.where(th_bad, RS.BOOL, tags)
    vals = jnp.where(th_bad, 0, vals)
    tv = tv & ~th_bad
    on = on & ~th_bad                                                  # returns [[false], targets]
    # 0. [C] scripts.ts:341-357 tryPrimaryHitEvent: substitute.onTryPrimaryHit (not side / field moves). Its
    #    getDamage is the one computed below for every target (same draws); per target, in order: that getDamage's
    #    messages, then no damage (undefined / null) -> '-fail' source [still], null (target false); else the damage
    #    capped at the substitute's hp, '-ohko' + removeVolatile when it breaks else '-activate' X 'move: Substitute'
    #    '[damage]', recoil, drain (ceil, '[from] drain'), AfterSubDamage (Ice Spinner, Stone Axe); HIT_SUBSTITUTE
    #    (damage true, target null: no damage / effects / DamagingHit, but selfDrops and secondary rolls still run)
    #    Normal Gem's onSourceTryPrimaryHit (priority 0) runs before the substitute's (priority -1)
    from vgcjax.effects import batch_passive as BP
    st = BP.normal_gem(st, dex, u, move, st.exec.mtype, targets, tv, on & ~jnp.asarray(side_mode))
    from vgcjax.effects import volatiles as VO
    subbed = tv & VO.sub_blocks(st, dex, u, move, targets) & ~jnp.asarray(side_mode)
    from vgcjax.effects import batch9a as B9A

    # 1. getSpreadDamage
    st, res, rng, crit_t, dmsgs = get_damage(st, dex, rng, cfg, u, move, targets, spread, hit_no, tv,
                                             mtype=st.exec.mtype, bp=st.exec.bp, subbed=subbed)
    tags, vals = RS.where(tv, res, (tags, vals))
    sub_ok = jnp.zeros(NT, bool)
    if "substitute" in ids.CONDITIONS:
        c_sub = CO.cid("substitute")
        hp_slot = CO.slot_of("substitute", "hp")
        num = RS.is_num((tags, vals))
        dn_, dd_ = dex.move_drain[move, 0].astype(I32), jnp.maximum(dex.move_drain[move, 1].astype(I32), 1)
        from vgcjax.effects import move_callbacks as MC_sub
        sf_sub = MC_sub.sheer_force(st, dex, u, move)[0]
        for j in range(NT):
            sj = subbed[j]
            t = jnp.clip(targets[j], 0, 7)
            st = emit_damage_msgs(st, dmsgs, targets, j, sj, berry=False)
            fail = sj & ~num[j]
            st = EV.emit(st, fail, EV.EV_FAIL, actor=u)
            st = EV.attr_last_move(st, fail, EV.F_STILL)
            hit = sj & num[j]
            # the substitute's hp is stored doubled (PS keeps Metal Burst's unfloored damage * 1.5 there)
            shp2 = CO.vol_state(st, t, c_sub)[hp_slot].astype(I32)
            d2 = jnp.minimum(2 * vals[j] + B9A.metal_burst_half(st, u, move).astype(I32), shp2)
            d = d2 // 2
            nh = shp2 - d2
            broken = hit & (nh <= 0)
            st = EV.emit(st, broken & (dex.move_ohko[move] > 0), EV.EV_OHKO)
            st = CO.set_vol_field(st, t, c_sub, hp_slot, nh, hit & ~broken)
            st, rng, _ = CO.remove_volatile(st, dex, rng, t, c_sub, broken)
            st = EV.emit(st, hit & ~broken, EV.EV_ACTIVATE, actor=t, move=CO.eff("substitute"))
            m = st.mons
            st = st.replace(mons=m.replace(last_damage=mset(m.last_damage, u, d, hit)))
            st = apply_recoil(st, dex, u, move, d, hit & (d > 0))
            st, _ = battle_heal(st, u, (d * dn_ + dd_ - 1) // dd_, hit & (dn_ > 0), drain_of=t)
            src_up = mget(st.mons.hp, u) > 0                               # onAfterSubDamage: source.hp
            if opt_id("MOVE_ICESPINNER") > 0:
                st, rng = SC.clear_terrain(st, dex, rng, hit & src_up & (move == opt_id("MOVE_ICESPINNER")))
            if opt_id("MOVE_STEELROLLER") > 0:                         # data/moves.ts steelroller.onAfterSubDamage
                st, rng = SC.clear_terrain(st, dex, rng, hit & (move == opt_id("MOVE_STEELROLLER")))
            if opt_id("MOVE_STONEAXE") > 0 and "stealthrock" in ids.CONDITIONS:
                st, rng, _ = SC.add_side_condition(st, dex, rng, 1 - side_of(u), CO.cid("stealthrock"),
                                                   hit & src_up & ~sf_sub & (move == opt_id("MOVE_STONEAXE")),
                                                   source=u, source_effect=C.eff_move(move))
            st, rng = BD.after_sub_damage(st, dex, rng, u, move, targets[j], hit, sf_sub)   # Ceaseless Edge, Mortal Spin
            from vgcjax.effects import batch_forme as BF_sub          # runEvent('AfterSubDamage'): Air Balloon
            st = BF_sub.air_balloon_pop(st, t, hit)
            tags = tags.at[j].set(jnp.where(hit, RS.BOOL, jnp.where(fail, RS.NULL, tags[j])))
            vals = vals.at[j].set(jnp.where(hit, 1, jnp.where(fail, 0, vals[j])))
            sub_ok = sub_ok.at[j].set(hit)
    tv = tv & ~subbed
    for j in range(NT):
        st = emit_damage_msgs(st, dmsgs, targets, j, tv[j])
    tv = tv & ~RS.is_false((tags, vals))

    # 2. spreadDamage (PS: sim/battle.ts:2108-2210) + drain (PS :2181-2186, sequential on the user)
    m = st.mons
    hp_t = mget(m.hp, targets).astype(I32)
    mx_t = mget(m.maxhp, targets).astype(I32)
    numeric = RS.is_num((tags, vals))
    hp0 = hp_t <= 0
    inactive = ~mget(m.is_active, targets)
    go = tv & numeric & ~hp0 & ~inactive
    amt = jnp.where(vals != 0, jnp.maximum(vals, 1), 0)
    # runEvent('Damage', target, source, move): Sturdy (priority -30: at full HP, damage >= hp -> '-ability' X
    # Sturdy, hp - 1), then Focus Sash (priority -40)
    from vgcjax.effects import items as IT
    from vgcjax.effects import batch_forme as BF
    # Disguise onDamage (priority 1: '-activate', busted, 0; the event stops) (effects/batch_forme.py); Berserk's
    # onDamage is effects/batch_reactive.py berserk_damage
    st, dsg = BF.disguise_damage(st, targets, go)
    amt = jnp.where(dsg, 0, amt)
    from vgcjax.effects import batch7c as B7C                            # Endure onDamage (priority -10)
    amt, endu = B7C.endure_damage(st, targets, amt, go & ~dsg & (amt > 0))
    m = st.mons
    stu = go & (amt > 0) & (mget(m.ability, targets) == opt_id("ABILITY_STURDY")) & (hp_t == mx_t) & (amt >= hp_t)
    amt = jnp.where(stu, hp_t - 1, amt)
    amt, sash = IT.focus_sash(st, targets, amt, go & (amt > 0))
    hit_t = go & (amt > 0)
    dealt = jnp.where(hit_t, jnp.minimum(amt, hp_t), 0)
    new_hp = hp_t - dealt
    last_j = NT - 1 - jnp.argmax(go[::-1])                                  # source.lastDamage: last target
    m = m.replace(hp=mset_many(m.hp, targets, new_hp, hit_t),
                  hurt_this_turn=mset_many(m.hurt_this_turn, targets, new_hp, go & (dealt != 0)),
                  last_damage=mset(m.last_damage, u, dealt[last_j], jnp.any(go)))
    st = F.faint_many(st.replace(mons=m), targets, hit_t & (hp_t - amt <= 0), src=u)
    from vgcjax.effects import batch_reactive as BR                     # Berserk onDamage (priority 0, state only)
    st = BR.berserk_damage(st, targets, go, (dex.move_multihit[move][0] > 0) | BD.is_beat_up(move) |
                           parental_bond(st, dex, u, move, st.exec.spread_hit))     # Beat Up: onModifyMove multihit
    tags, vals = RS.where(tv & numeric, RS.where(hp0, RS.R(RS.NUM, 0), RS.where(inactive, RS.R(RS.BOOL, 0),
                                                                                 RS.R(RS.NUM, dealt))), (tags, vals))
    drain_n = dex.move_drain[move, 0].astype(I32)
    drain_d = jnp.maximum(dex.move_drain[move, 1].astype(I32), 1)
    m = st.mons
    hp_u = mget(m.hp, u).astype(I32)
    mx_u = mget(m.maxhp, u).astype(I32)
    act_u = mget(m.is_active, u)
    healed = jnp.zeros((), bool)
    hb_u = BD.heal_blocked(st, u)                                      # drain's TryHeal: Heal Block
    from vgcjax.effects import batch7b as B7B
    for j in range(NT):
        st = EV.emit(st, dsg[j], EV.EV_ACTIVATE, actor=targets[j], move=BF.aeff("disguise"))
        st = B7C.endure_activate(st, targets[j], endu[j])
        st = EV.emit(st, stu[j], EV.EV_ABILITY, actor=targets[j], move=T.ABILITY_BASE + opt_id("ABILITY_STURDY") - 1)
        st = IT.use_item(st, targets[j], sash[j])                 # '-enditem' X Focus Sash (inside the Damage event)
        pct, col = EV.hp_public(new_hp[j], mx_t[j])
        st = EV.emit(st, go[j], EV.EV_DAMAGE, actor=targets[j], v1=pct, v2=col)  # PS: sim/battle.ts:2171
        a = (2 * dealt[j] * drain_n + drain_d) // (2 * drain_d)                    # Math.round
        a = B7B.big_root(st, u, a, drain_n > 0)                         # heal(..., 'drain'): TryHeal Big Root
        ok = go[j] & (dealt[j] > 0) & (drain_n > 0) & (a != 0) & (hp_u > 0) & act_u & (hp_u < mx_u) & ~hb_u
        hp_u = jnp.where(ok, jnp.minimum(mx_u, hp_u + a), hp_u)
        pu, cu = EV.hp_public(hp_u, mx_u)
        st = EV.emit(st, ok, EV.EV_HEAL, actor=u, target=targets[j], v1=pu, v2=cu, flags=EV.F_DRAIN)
        healed = healed | ok
    st = st.replace(mons=st.mons.replace(hp=mset(st.mons.hp, u, hp_u, healed)))
    tv = tv & ~RS.is_false((tags, vals))

    # 3. runMoveEffects (PS: sim/battle-actions.ts:1241-1372), per-target work batched
    tv_in = jnp.asarray(tvalid) & on
    da = RS.R(RS.UNDEF)                 # damage.reduce(combineResults) over this call's targets (undefined is neutral)
    for j in range(NT):
        da = RS.where(tv_in[j], RS.combine(da, (tags[j], vals[j])), da)
    # Clangorous Soul's onTryHit applied (and deleted) move.boosts
    has_boosts = jnp.any(dex.move_boosts[move] != 0) & (move != opt_id("MOVE_CLANGOROUSSOUL"))
    heal_n = dex.move_heal[move, 0].astype(I32)
    heal_d = jnp.maximum(dex.move_heal[move, 1].astype(I32), 1)
    force_sw = dex.move_force_switch[move] == 1
    self_switch = dex.move_self_switch[move] > 0
    selfdestruct_ifhit = dex.move_selfdestruct[move] == 2
    m = st.mons
    not_fainted = ~mget(m.fainted, targets)
    on_b = tv & has_boosts & not_fainted
    st, br, bmsg = boost_v(st, targets, dex.move_boosts[move], on_b, order=dex.move_boost_order[move], primary=True,
                           source=u, effect=C.eff_move(move),
                           has_secondaries=(dex.move_nsec[move] > 0) & ~MC_sf_any(st, dex, u, move))
    did = RS.where(on_b, RS.combine(RS.R(RS.UNDEF), br), RS.R(jnp.full(NT, RS.UNDEF, I32)))
    m = st.mons
    do_heal = tv & (heal_n > 0) & not_fainted
    hp2 = mget(m.hp, targets).astype(I32)
    mx2 = mget(m.maxhp, targets).astype(I32)
    full = hp2 >= mx2
    heal_amt = (2 * mx2 * heal_n + heal_d) // (2 * heal_d)
    heal_amt = jnp.where((heal_amt > 0) & (heal_amt <= 1), 1, heal_amt)
    # battle.heal's runEvent('TryHeal') (after the move's own full-hp check): Heal Block -> false -> '-fail' source
    # [still] (PS sim/battle-actions.ts runMoveEffects heal: !d && d !== 0 && d !== null)
    hblk = do_heal & ~full & (heal_amt != 0) & BD.heal_blocked(st, targets)
    hok = do_heal & ~full & (heal_amt != 0) & (hp2 > 0) & mget(m.is_active, targets) & (hp2 < mx2) & ~hblk
    new_h = jnp.minimum(mx2, hp2 + heal_amt)
    st = st.replace(mons=m.replace(hp=mset_many(m.hp, targets, new_h, hok)))
    hr = RS.where(heal_amt == 0, RS.R(RS.NUM, 0), RS.where(hok, RS.R(RS.NUM, new_h - hp2), RS.R(RS.BOOL, 0)))
    heal_fail = do_heal & (full | (~RS.truthy(hr) & ~((hr[0] == RS.NUM) & (hr[1] == 0))))
    fail_full = do_heal & full                                                    # PS :1257-1259
    tags, vals = RS.where(heal_fail, RS.combine((tags, vals), RS.R(RS.BOOL, 0)), (tags, vals))
    cont = tv & ~heal_fail
    did = RS.where(do_heal & ~heal_fail, RS.R(RS.BOOL, 1), did)
    cs_side = jnp.stack([F.can_switch(st, 0) > 0, F.can_switch(st, 1) > 0])
    cs = cs_side[side_of(jnp.clip(targets, 0, 7))]
    css = cs_side[side_of(u)]                     # faint() only queues: canSwitch is unchanged within the loop
    from vgcjax.effects import batch_md as BMD    # selfSwitch: && !source.volatiles['commanded'] (PS :1350, :1370)
    cmd_u = BMD.is_commanded(st, u)
    css = css & ~cmd_u
    mstatus = dex.move_status[move].astype(I32)
    memento = jnp.zeros((), bool)
    ps_fail = jnp.zeros((), bool)
    from vgcjax.effects import statuses as STS
    # status for every remaining target at once (independent per target; messages emitted in the loop)
    st, rng, sres_v, smsg = STS.try_set_status_v(st, dex, rng, targets, mstatus, cont & (mstatus > 0), u,
                                                 C.eff_move(move), mstatus)
    # per target, in PS order (PS :1247-1345): boost / heal messages, status, (volatile / side / slot / weather /
    # terrain / pseudoWeather: M3), forceSwitch, (Hit: M3), selfdestruct ifHit, selfSwitch
    for j in range(NT):
        st = emit_boost(st, bmsg, targets[j], j)
        ph, chh = EV.hp_public(new_h[j], mx2[j])
        st = EV.emit(st, hok[j], EV.EV_HEAL, actor=targets[j], v1=ph, v2=chh)
        st = EV.emit(st, fail_full[j], EV.EV_FAIL, actor=targets[j], flags=EV.F_HEAL)
        st = EV.attr_last_move(st, fail_full[j], EV.F_STILL)
        st = EV.emit(st, hblk[j], EV.EV_FAIL, actor=u)
        st = EV.attr_last_move(st, hblk[j], EV.F_STILL)
        cj = cont[j]
        dj = (did[0][j], did[1][j])
        tj = (tags[j], vals[j])
        st = STS.emit_status_msgs(st, smsg, j, targets[j])
        from vgcjax.effects import berries as BE                       # AfterSetStatus: Lum Berry
        st, rng = BE.after_set_status(st, dex, rng, smsg, j, targets[j])
        sres = (sres_v[0][j], sres_v[1][j])
        sfail = cj & (mstatus > 0) & ~RS.truthy(sres)                  # `!hitResult && move.status` -> continue
        tj = RS.where(sfail, RS.combine(tj, RS.R(RS.BOOL, 0)), tj)
        da = RS.where(heal_fail[j] | sfail, RS.combine(da, RS.R(RS.NULL)), da)
        cj = cj & ~sfail
        dj = RS.where(cj & (mstatus > 0), RS.combine(dj, sres), dj)
        # volatileStatus (PS :1291-1294): addVolatile; the result joins didSomething
        mvol = dex.move_volatile[move].astype(I32)
        vcands = CO.vol_candidates("move_volatile")
        if j > 0:                        # targets[1:]: only multi-target moves' volatiles (multi_target_moves)
            from vgcjax.core.dex import load_tables_np
            mv_ = load_tables_np()["move_volatile"]
            vcands = frozenset(ids.COND_BASE + int(mv_[m_]) - 1 for m_ in multi_target_moves() if int(mv_[m_]) > 0)
        st, rng, vres = CO.add_volatile(st, dex, rng, targets[j], mvol, cj & (mvol > 0), cands=vcands, source=u,
                                        source_effect=C.eff_move(move))
        dj = RS.where(cj & (mvol > 0), RS.combine(dj, vres), dj)
        # sideCondition (PS :1295-1298): target.side.addSideCondition(id, source, move)
        if j == 0:                       # moves with a sideCondition are side moves: one target
            msc = dex.move_side_cond[move].astype(I32)
            # target.side: foeSide -> the user's foe side (getMoveTargets lists fainted foes too), else the user's
            sc_side = jnp.where(dex.move_target[move] == T.TARGET_FOESIDE, 1 - side_of(u), side_of(u))
            st, rng, scres = SC.add_side_condition(st, dex, rng, sc_side, msc,
                                                   cj & (msc > 0), source=u, source_effect=C.eff_move(move))
            dj = RS.where(cj & (msc > 0), RS.combine(dj, scres), dj)
            # slotCondition (PS :1299-1302): target.side.addSlotCondition(target, id, source, move)
            mslot = dex.move_slot_cond[move].astype(I32)
            t0c = jnp.clip(targets[j], 0, 7)
            st, rng, slres = SC.add_slot_condition(st, dex, rng, side_of(t0c), jnp.maximum(position(st, t0c), 0), mslot,
                                                   cj & (mslot > 0), source=u, source_effect=C.eff_move(move))
            dj = RS.where(cj & (mslot > 0), RS.combine(dj, slres), dj)
            # weather / terrain (PS :1303-1310): field.setWeather / setTerrain(id, source, move)
            mw = dex.move_weather[move].astype(I32)
            st, rng, wres = WE.set_weather(st, dex, rng, mw, cj & (mw > 0), source=u, source_effect=C.eff_move(move))
            dj = RS.where(cj & (mw > 0), RS.combine(dj, wres), dj)
            mtr = dex.move_terrain[move].astype(I32)
            st, rng, tres = TR.set_terrain(st, dex, rng, mtr, cj & (mtr > 0), source=u, source_effect=C.eff_move(move))
            dj = RS.where(cj & (mtr > 0), RS.combine(dj, tres), dj)
            # pseudoWeather (PS :1307-1310): field.addPseudoWeather(id, source, move)
            mpw = dex.move_pseudo_weather[move].astype(I32)
            st, rng, pwres = SC.add_pseudo_weather(st, dex, rng, mpw, cj & (mpw > 0), source=u,
                                                   source_effect=C.eff_move(move))
            dj = RS.where(cj & (mpw > 0), RS.combine(dj, pwres), dj)
            if "gravity" in ids.CONDITIONS:          # Gravity onFieldStart's per-active part (effects/batch8b.py)
                from vgcjax.effects import batch8b as B8B
                st, rng = B8B.gravity_field_start(st, dex, rng, cj & (mpw == CO.cid("gravity")) & RS.truthy(pwres))
        dj = RS.where(cj & force_sw, RS.combine(dj, RS.R(RS.BOOL, cs[j].astype(I32))), dj)
        # Hit events (PS :1314-1335): onHitSide for side moves, else the move's onHit (runEvent('Hit'): M4)
        em_ = C.eff_move(move)
        side_mode_ = jnp.asarray(side_mode)
        all_t = dex.move_target[move] == T.TARGET_ALL
        # PS :1322-1338: an allyTeam move (Heal Bell, effects/batch9b.py) takes the `else` branch: singleEvent('Hit')
        ateam = dex.move_target[move] == T.TARGET_ALLYTEAM
        for hook_, on_ in (((ids.HOOK_HITFIELD, side_mode_ & all_t), (ids.HOOK_HITSIDE, side_mode_ & ~all_t & ~ateam))
                           if j == 0 else ()) + ((ids.HOOK_HIT, ~side_mode_ | ateam),):
            has_ = on_ & CO.registered_for(hook_, em_, effect_range=CO.MOVE_RANGE)
            hch = H.HookCtx.make(targets[j], u, em_)
            only_ = None if j == 0 else frozenset(ids.MOVE_BASE + m_ - 1 for m_ in multi_target_moves())   # targets[1:]
            hch, st, rng = CO.single_event(hook_, em_, st, dex, rng, hch, cj & has_, effect_range=CO.MOVE_RANGE,
                                           only=only_)
            dj = RS.where(cj & has_, RS.combine(dj, CO.event_result(hch)), dj)
        if j == 0:                                   # Fling's move.onHit (single-target; effects/batch8b.py)
            from vgcjax.effects import batch8b as B8B
            st, rng = B8B.fling_hit(st, dex, rng, targets[0], u, move, cj & ~side_mode_)
        # runEvent('Hit', target, source, move) (not side moves): Own Tempo onHit, a confusion move ->
        # '-immune' target 'confusion' '[from] ability: Own Tempo'
        if opt_id("ABILITY_OWNTEMPO") > 0 and "confusion" in ids.CONDITIONS:
            ot = cj & ~side_mode_ & (mget(st.mons.ability, jnp.clip(targets[j], 0, 7)) == T.ABILITY_OWNTEMPO) & (
                mvol == CO.cid("confusion"))
            st = EV.emit(st, ot, EV.EV_IMMUNE, actor=targets[j], move=CO.eff("confusion"),
                         v1=T.ABILITY_BASE + T.ABILITY_OWNTEMPO - 1)
        from vgcjax.effects import ability_reactions as AR
        st = AR.anger_point(st, targets[j], crit_t[j], cj & ~side_mode_)        # Anger Point onHit
        st = B7C.focuspunch_hit(st, dex, targets[j], move, cj & ~side_mode_)  # focuspunch.condition.onHit
        if j == 0:    # Transform / Skill Swap / Worry Seed onHit work (single-target status moves; effects/batch_copy.py)
            from vgcjax.effects import batch_copy as BC
            st, rng = BC.post_hit(st, dex, rng, u, targets[j], move, cj & ~side_mode_)
        memento = memento | (cj & selfdestruct_ifhit & ~RS.is_false(tj))
        # Parting Shot onHit: boost({atk: -1, spa: -1}, target, source); no change (and no Mirror Armor) -> delete
        # move.selfSwitch (data/moves.ts partingshot)
        if opt_id("MOVE_PARTINGSHOT") > 0:
            ps_on = cj & ~side_mode_ & (move == T.MOVE_PARTINGSHOT)
            st, ps_r = boost(st, targets[j], jnp.zeros(7, I32).at[0].set(-1).at[2].set(-1), ps_on, primary=True,
                             source=u, effect=C.eff_move(move))
            ps_ma = mget(st.mons.ability, jnp.clip(targets[j], 0, 7)) == opt_id("ABILITY_MIRRORARMOR")
            ps_fail = ps_fail | (ps_on & ~RS.truthy(ps_r) & ~ps_ma)       # !target.hasAbility('mirrorarmor')
            dj = RS.where(ps_on, RS.combine(dj, RS.R(RS.BOOL, 1)), dj)   # singleEvent('Hit') -> true (no return)
        self_switch_j = self_switch & ~ps_fail
        dj = RS.where(cj & self_switch_j, RS.where(css, RS.R(RS.BOOL, 1), RS.combine(dj, RS.R(RS.BOOL, 0))), dj)
        dj = RS.where(dj[0] == RS.UNDEF, RS.R(RS.BOOL, 1), dj)
        tj = RS.where(cj, RS.combine(tj, RS.null_to_false(dj)), tj)
        da = RS.where(cj, RS.combine(da, dj), da)
        tags, vals = tags.at[j].set(tj[0]), vals.at[j].set(tj[1])
    st = F.faint(st, u, memento)                                       # selfdestruct 'ifHit' (Memento)
    m = st.mons
    has_self = jnp.any(dex.move_self_boosts[move] != 0) | (dex.move_self_volatile[move] > 0) | \
        (move == opt_id("MOVE_BATONPASS")) | (move == opt_id("MOVE_SHEDTAIL"))   # self: {onHit} (moveData.self)
    # PS :1352-1358: a primary effect that did nothing (didAnything === false) -> '-fail' source [still]
    fail_msg = on & (da[0] == RS.BOOL) & (da[1] == 0) & ~has_self & (dex.move_self_chance[move] < 0) & \
        (dex.move_selfdestruct[move] == 0)
    st = EV.emit(st, fail_msg, EV.EV_FAIL, actor=u)
    st = EV.attr_last_move(st, fail_msg, EV.F_STILL)
    did_nothing = ~RS.truthy(da) & ~((da[0] == RS.NUM) & (da[1] == 0)) & ~has_self & (dex.move_selfdestruct[move] == 0)
    # PS :1366-1368: (canSwitch(source.side) || move.id === 'revivalblessing')
    set_flag = on & ~did_nothing & self_switch & ~ps_fail & (mget(m.hp, u) > 0) & \
        (css | (move == opt_id("MOVE_REVIVALBLESSING"))) & ~cmd_u
    st = st.replace(mons=m.replace(switch_flag=mset(m.switch_flag, u, move + 2, set_flag)))
    tv = tv & RS.hit_or_zero((tags, vals))

    # 4. selfDrops (self.boosts): SELF_EFFECT_ROLL only when self.chance is defined (contract §6)
    self_b = dex.move_self_boosts[move]
    has_self_boosts = jnp.any(self_b != 0)
    any_target = jnp.any(tv | sub_ok)                                    # a substitute target is null, not false
    self_chance = dex.move_self_chance[move].astype(I32)
    skey = C.dkey(st, ids.DK_SELF_EFFECT_ROLL, actor=u, subject=C.eff_move(move), hit=hit_no)
    from vgcjax.effects import move_callbacks as MC_
    sroll, rng = R.randint(rng, skey, 0, 100, active=any_target & has_self_boosts & (self_chance >= 0) &
                           ~MC_.sheer_force(st, dex, u, move)[0])
    from vgcjax.effects import move_callbacks as MC_
    sf_self, _ = MC_.sheer_force(st, dex, u, move)                     # Sheer Force deletes move.self
    apply_self = any_target & has_self_boosts & ((self_chance < 0) | (sroll < self_chance)) & ~sf_self
    st, _ = boost(st, u, self_b, apply_self, source=u, simple=True)            # self-sourced
    # self.volatileStatus (no self.boosts): moveHit(source, source, move, move.self) per target -> addVolatile
    # (Hyper Beam family: mustrecharge; a second target finds it present: no onRestart, false)
    self_vol = dex.move_self_volatile[move].astype(I32)
    st, rng, _ = CO.add_volatile(st, dex, rng, u, jnp.maximum(self_vol, 1),
                                 any_target & (self_vol > 0) & ~has_self_boosts & ~sf_self,
                                 source=u, source_effect=C.eff_move(move), cands=CO.vol_candidates("move_self_volatile"))
    from vgcjax.effects import moves_b2 as MB2
    st = MB2.double_shock_self(st, u, move, any_target)                 # self.onHit

    # 5. secondaries, PS order per target then per secondary; SECONDARY draws only for numeric chance. Target boosts
    #    touch only that target (batched per secondary); the user's self-boosts run as a scalar recurrence.
    from vgcjax.effects import move_callbacks as MC_
    sf, _ = MC_.sheer_force(st, dex, u, move)                          # Sheer Force: secondaries / self deleted
    nsec = jnp.where(sf, 0, dex.move_nsec[move])
    # secondaries order: the move's own, then King's Rock's (onModifyMove, while still held), then Fling's flung-item
    # effect (onPrepareHit; a flung King's Rock gives both: [{10, flinch}, {flinch}]: data/items.ts:3228-3240,
    # data/moves.ts:5763-5771)
    from vgcjax.effects import batch9c as B9C_kr                      # King's Rock onModifyMove: +{10, flinch}
    kr, kr_k = B9C_kr.kings_rock(st, dex, u, move, sf)
    from vgcjax.effects import batch9b as B9B_kr
    kr = kr & ~B9B_kr.future_running(st)          # futuremove's hitMove (new Move(moveData)): no ModifyMove event
    nsec = nsec + kr.astype(nsec.dtype)
    kr_at = [kr & (kr_k == k) for k in range(2)]
    kr_oks = []
    from vgcjax.effects import batch8b as B8B                           # Fling: item.fling.status / volatileStatus
    fl_on, fl_status, fl_vol = B8B.fling_secondary(st, dex, u, move)
    fl_k = nsec
    fl_at = [fl_on & (fl_k == k) for k in range(2)]
    nsec = jnp.where(fl_on, nsec + 1, nsec)
    oks = []
    oks_self = []
    # null (substitute) targets share the key target -1; the oracle numbers same-key rolls by occurrence, so a second
    # null target's rolls get ord >= nsec with chance undefined -> don't-care (contract §6): only the first draws
    first_null = sub_ok & (jnp.cumsum(sub_ok.astype(I32)) == 1)
    for k in range(2):
        live = (tv | first_null) & (k < nsec)        # a substitute target still rolls; only self effects apply
        chance = jnp.where(kr_at[k], 10, jnp.where(fl_at[k], -1, dex.move_sec_chance[move, k].astype(I32)))
        # the draw key's target is the (null -> -1) secondaries() loop target
        key = C.dkey(st, ids.DK_SECONDARY, actor=u, target=jnp.where(sub_ok, -1, targets), subject=C.eff_move(move),
                     hit=hit_no, ord=k)
        roll, rng = R.randint_v(rng, key, 0, 100, active=live & (chance >= 0))
        ok_k = live & ((chance < 0) | (roll < chance))
        kr_oks.append(ok_k & ~sub_ok & kr_at[k])
        ok_k = ok_k & ~kr_at[k]                                         # the move's own secondary k
        oks_self.append(ok_k)
        oks.append(ok_k & ~sub_ok)
    tmsgs = []
    for k in range(2):
        sb = dex.move_sec_boosts[move, k]
        st, _, msg = boost_v(st, targets, sb, oks[k] & jnp.any(sb != 0) & ~mget(st.mons.fainted, targets), source=u,
                             effect=C.eff_move(move), has_secondaries=True)
        tmsgs.append(msg)
    m = st.mons
    cur_u = mget(m.boosts, u).astype(I32)
    cur_u0 = cur_u
    base_u = (mget(m.hp, u) > 0) & mget(m.is_active, u) & (st.sides.pokemon_left[1 - side_of(u)] > 0)
    up = down = applied = jnp.zeros((), bool)
    smsgs = {}
    for j in range(NT):
        for k in range(2):
            ssb = dex.move_sec_self_boosts[move, k].astype(I32)
            ssb = jnp.where(mget(m.ability, u) == opt_id("ABILITY_CONTRARY"), -ssb, ssb)   # ChangeBoost: Contrary
            from vgcjax.effects import batch7c as B7_                   # ChangeBoost: Simple
            ssb = B7_.simple_double(st, u, ssb)
            g = oks_self[k][j] & jnp.any(ssb != 0) & base_u
            cur_u, capped, smsgs[j, k] = boost_math(cur_u, ssb, g)
            succ = g & jnp.any(capped != 0)
            up, down = up | (succ & jnp.any(capped > 0)), down | (succ & jnp.any(capped < 0))
            applied = applied | g
    m = m.replace(boosts=mset(m.boosts, u, cur_u, applied),
                  stats_raised_this_turn=mset(m.stats_raised_this_turn, u, True, up),
                  stats_lowered_this_turn=mset(m.stats_lowered_this_turn, u, True, down))
    st = st.replace(mons=m)
    from vgcjax.effects import batch_md as BMD          # the self boosts' AfterBoost: a foe's Mirror Herb
    if BMD.FOEB:
        st = BMD.mirror_herb_foe_after_boost(st, jnp.asarray(u, I32)[None], (cur_u - cur_u0)[None], None,
                                             C.eff_move(move), applied)
    # secondary status per secondary index, every target at once (k = 0 then 1: both may hit one target)
    sec_msgs = []
    for k in range(2):
        sst = dex.move_sec_status[move, k].astype(I32)
        sst = jnp.where(fl_at[k], fl_status, sst)
        st, rng, _, msg = STS.try_set_status_v(st, dex, rng, targets, sst, oks[k] & (sst > 0), u, C.eff_move(move),
                                               mstatus)
        sec_msgs.append(msg)
    # per target j, per secondary k (j-major, as PS's loops): one traced body in a fori_loop over q = 2j + k
    # (compile size: the boost / status / Lum / volatile / onHit chain was inlined NT x 2 times)
    from vgcjax.effects import berries as BE                           # AfterSetStatus: Lum Berry
    from vgcjax.effects import moves_b1 as MB1                         # secondary.onHit callbacks
    stk = lambda xs: jax.tree_util.tree_map(lambda *a: jnp.stack(a), *xs)  # noqa: E731
    tm_k, sm_k = stk(tmsgs), stk(sec_msgs)
    sm_jk = stk([stk([smsgs[j, k] for k in range(2)]) for j in range(NT)])
    oks_k, kroks_k = jnp.stack(oks), jnp.stack(kr_oks)                 # [2, NT]
    kr_k, fl_k2 = jnp.stack(kr_at), jnp.stack(fl_at)
    svol_k = jnp.stack([dex.move_sec_volatile[move, k].astype(I32) for k in range(2)])

    def sec_body(q, carry):
        st, rng = carry
        j, k = q // 2, q % 2
        tj = targets[j]
        pick = lambda tree, i: jax.tree_util.tree_map(lambda x: x[i], tree)  # noqa: E731
        # moveHit(target, source, move, secondary, isSecondary) -> runMoveEffects: boosts, status, volatile (M3)
        st = emit_boost(st, pick(tm_k, k), tj, j)
        smk = pick(sm_k, k)
        st = STS.emit_status_msgs(st, smk, j, tj)
        st, rng = BE.after_set_status(st, dex, rng, smk, j, tj)
        svol = jnp.where(kr_k[k], ids.CONDITIONS.index("flinch"), jnp.where(fl_k2[k], fl_vol, svol_k[k]))
        st, rng, _ = CO.add_volatile(st, dex, rng, tj, svol, (oks_k[k, j] | kroks_k[k, j]) & (svol > 0),
                                     cands=CO.vol_candidates("move_sec_volatile"), source=u,
                                     source_effect=C.eff_move(move))
        st, rng = MB1.secondary_special(st, dex, rng, u, move, tj, k, oks_k[k, j], hit_no)
        st = emit_boost(st, pick(pick(sm_jk, j), k), u)
        return st, rng
    st, rng = jax.lax.fori_loop(0, 2 * NT, sec_body, (st, rng))

    # 6. forceSwitch -> forceSwitchFlag (HOOK DragOut)
    m = st.mons
    go6 = tv & force_sw & (mget(m.hp, targets) > 0) & (mget(m.hp, u) > 0) & cs
    # runEvent('DragOut', target, source, move): commanded / commanding (priority 2) -> false: a Status move
    # '-fail' source [still], damage[i] = false (PS :1421-1425); then Guard Dog -> '-activate' target 'ability: Guard
    # Dog', null
    from vgcjax.effects import batch_md as BMD
    if BMD.CMD:
        cmd6 = go6 & BMD.drag_out_blocked(st, targets)
        f6 = cmd6 & (dex.move_category[move] == T.CAT_STATUS)
        for j in range(NT):
            st = EV.emit(st, f6[j], EV.EV_FAIL, actor=u)
            st = EV.attr_last_move(st, f6[j], EV.F_STILL)
        tags, vals = jnp.where(f6, RS.BOOL, tags), jnp.where(f6, 0, vals)
        tv = tv & ~f6                                        # PS :1167-1169: a false damage drops the target
        go6 = go6 & ~cmd6
    gd = go6 & (mget(m.ability, jnp.clip(targets, 0, 7)) == opt_id("ABILITY_GUARDDOG"))
    for j in range(NT):
        st = EV.emit(st, gd[j], EV.EV_ACTIVATE, actor=targets[j], move=T.ABILITY_BASE + opt_id("ABILITY_GUARDDOG") - 1)
    go6 = go6 & ~gd
    m = st.mons
    st = st.replace(mons=m.replace(force_switch_flag=mset_many(m.force_switch_flag, targets, True, go6)))
    # runEvent('DamagingHit', damagedTargets, pokemon, move, damage) ([C] scripts.ts:403-411): targets with numeric
    # damage, left to right. AfterHit / EmergencyExit: M3
    damaged = tv & RS.is_num((tags, vals))
    from vgcjax.effects import ability_reactions as AR
    st, rng = AR.damaging_hit_first(st, dex, rng, targets, damaged, u, move, hit_no)
    from vgcjax.effects import items as IT
    st, rng = IT.rocky_helmet(st, dex, rng, targets, damaged, u, move)        # onDamagingHitOrder 2
    st, dh_msgs, dh_on = AR.damaging_hit_boosts(st, dex, targets, damaged, u, move, st.exec.mtype)
    u_ab0 = mget(st.mons.ability, u)          # handlers are collected before any runs: the source's onSource ones stay
    from vgcjax.effects import batch9c as B9C
    from vgcjax.effects import hazards as HZ

    def _dh_target(j, c):                     # one traced copy for the target slots (fori_loop: compile size)
        st, rng = c
        hc = H.HookCtx.make(targets[j], u, C.eff_move(move), relay=(RS.NUM, vals[j]))
        hc, st, rng = H.run_event("DamagingHit", st, dex, rng, hc, branches=H.dispatch(ids.HOOK_DAMAGINGHIT),
                                  on=damaged[j])
        st, rng = AR.damaging_hit(st, dex, rng, j, targets[j], damaged[j], u, move, st.exec.mtype, hit_no, dh_msgs,
                                  dh_on)
        st, rng = HZ.toxic_debris(st, dex, rng, targets[j], damaged[j], move)    # Toxic Debris (holder's DamagingHit)
        st = BF.illusion_damaging_hit(st, targets[j], damaged[j])     # Illusion onDamagingHit (ability)
        st, rng = B9C.damaging_hit(st, dex, rng, targets[j], damaged[j], u, move)   # Seed Sower / Mummy / W. Spirit
        st = BF.air_balloon_pop(st, targets[j], damaged[j])           # Air Balloon onDamagingHit (item: subOrder 8)
        from vgcjax.effects import batch_md as BMD                     # Weakness Policy onDamagingHit (item)
        st = BMD.weakness_policy(st, targets[j], damaged[j], dmsgs[0][j], dmsgs[1][j])
        st, rng = AR.poison_touch(st, dex, rng, targets[j], damaged[j], u, move, hit_no, u_ab=u_ab0)  # onSource last
        return st, rng
    st, rng = jax.lax.fori_loop(0, NT, _dh_target, (st, rng))
    from vgcjax.effects import moves_b1 as MB1                       # singleEvent('AfterHit', move) per target
    for j in range(NT):
        st = MB1.knock_off(st, dex, targets[j], u, move, damaged[j])
    if opt_id("MOVE_ICESPINNER") > 0:                               # Ice Spinner onAfterHit: clearTerrain()
        st, rng = SC.clear_terrain(st, dex, rng, jnp.any(damaged) & (move == opt_id("MOVE_ICESPINNER")))
    if opt_id("MOVE_STONEAXE") > 0 and "stealthrock" in ids.CONDITIONS:   # Stone Axe onAfterHit (not Sheer Force)
        from vgcjax.effects import move_callbacks as MC_sa
        sa = jnp.any(damaged) & (move == opt_id("MOVE_STONEAXE")) & ~MC_sa.sheer_force(st, dex, u, move)[0]
        st, rng, _ = SC.add_side_condition(st, dex, rng, 1 - side_of(u), CO.cid("stealthrock"), sa, source=u,
                                           source_effect=C.eff_move(move))
    st, rng = BD.after_hit(st, dex, rng, u, move, targets, damaged)       # Ceaseless Edge / Mortal Spin onAfterHit
    st = AR.emergency_exit(st, u, u_hp0, on & ~jnp.asarray(side_mode) & jnp.any(damaged))   # [C] scripts.ts:407-419
    return st, rng, (tags, vals)


# ------------------------------------------------------------------ hitStepBreakProtect (PS: sim/battle-actions.ts:817-841)
PROTECT_VOLATILES = ("banefulbunker", "burningbulwark", "kingsshield", "obstruct", "protect", "silktrap", "spikyshield")
GUARD_SIDECONDS = ("craftyshield", "matblock", "quickguard", "wideguard")


def break_protect(st, dex, rng, u, move, targets, on):
    """Remove each protection volatile and guard side condition from targets on[j]; '-activate' X 'move: Feint' (or
    'move: <move>' [broken]) and delete stall when one broke."""
    from vgcjax.effects import conditions as CO_
    from vgcjax.effects import sideconds as SC_
    from vgcjax.effects import hooks as H_
    # only conditions the engine can create (a registered handler); the others never exist in a battle
    impl = {h.effect for (_, _, _), h in H_._REGISTRY.items()}
    vols = [v for v in PROTECT_VOLATILES if v in ids.CONDITIONS and CO_.eff(v) in impl]
    guards = [g for g in GUARD_SIDECONDS if g in ids.CONDITIONS and CO_.eff(g) in impl]
    for j in range(NT):
        t = targets[j]
        broke = jnp.zeros((), bool)
        for v in vols:
            if v in ids.CONDITIONS:
                st, rng, r = CO_.remove_volatile(st, dex, rng, t, CO_.cid(v), on[j])
                broke = broke | r
        for g in guards:
            if g in ids.CONDITIONS:
                s_ = side_of(jnp.clip(t, 0, 7))
                had = CO_.has_side(st, s_, CO_.cid(g))
                st, rng = SC_.remove_side_condition(st, dex, rng, s_, CO_.cid(g), on[j])
                broke = broke | (on[j] & had)
        # the PublicEvents reducer keeps no '[broken]' tag (oracle/lib/protocol.js '-activate')
        st = EV.emit(st, broke, EV.EV_ACTIVATE, actor=t, move=C.eff_move(move))
        c = CO_.cid("stall")
        st = CO_._set_vol_bit(st, t, c, False, broke)
        st = CO_.set_vol_state(st, t, c, jnp.zeros(6, I16), broke)
    return st, rng


# ------------------------------------------------------------------ resumable move execution (ADR-104 option 4)
# runMove -> useMove -> trySpreadMoveHit -> Champions hit loop, split at the hits: move_begin runs every prelude and
# stores what the PS call stack keeps (st.exec); move_hit runs one hit per micro-step; move_end runs every tail in
# PS order (hit loop, trySpreadMoveHit, useMove, runMove).
def _exec_where(on, new: S.Exec, old: S.Exec) -> S.Exec:
    return jax.tree_util.tree_map(lambda a, b: jnp.where(on, a, b), new, old)


BOUNCE_SLOT = -3                     # queue-free move_slot of a Magic Bounce reflection (useMove, no runMove)


def move_begin(st, dex, rng, cfg, side, b, move_slot, move_id, target_loc, orig, on, source_effect=0):
    """move_begin_front then move_begin_back. Returns (st, rng)."""
    st, rng, carry = move_begin_front(st, dex, rng, cfg, side, b, move_slot, move_id, target_loc, orig, on,
                                      source_effect)
    return move_begin_back(st, dex, rng, cfg, carry)


def move_begin_front(st, dex, rng, cfg, side, b, move_slot, move_id, target_loc, orig, on, source_effect=0):
    """PS runMove (sim/battle-actions.ts:267-418) up to useMove, useMoveInner (:429-582) up to trySpreadMoveHit,
    trySpreadMoveHit (:612-682) steps 0-1. `source_effect`: the queue action's sourceEffect MoveId (runMove
    options.sourceEffect -> move.sourceEffect, :486-488; Round). Returns (st, rng, carry for move_begin_back)."""
    on = jnp.asarray(on)
    u = jnp.asarray(side, I32) * 4 + jnp.asarray(b, I32)
    move = jnp.asarray(move_id, I32)
    # a Magic Bounce reflection (move_slot BOUNCE_SLOT): useMove only (no runMove: no BeforeMove, PP, lastMove,
    # Pressure, choice lock), target = the original user, pranksterBoosted false
    bnc = jnp.asarray(move_slot, I32) == BOUNCE_SLOT
    sc = st.scratch
    st = st.replace(scratch=sc.replace(bounce_pending=sc.bounce_pending & ~(on & bnc),
                                       bounce_running=sc.bounce_running | (on & bnc)))
    bp_entry = st.scratch.bounce_pending
    on_rmv = on & ~bnc
    # ---- runMove
    m = st.mons
    st = st.replace(mons=m.replace(active_move_actions=mset(m.active_move_actions, u, mget(m.active_move_actions, u) + 1, on_rmv)))
    from vgcjax.effects import locked as LK
    locked = LK.locked(st, u)[0] & ~bnc
    recharge = jnp.asarray(move_slot, I32) == LK.RECHARGE_SLOT
    # Recharge (target undefined): getTarget's draw is side.randomFoe, a don't-care draw (effects/locked.py)
    target, rng = get_target(st, dex, rng, u, move, target_loc, orig, on_rmv & ~recharge)
    target = jnp.where(bnc, jnp.asarray(orig, I32), target)
    # HOOK(H2) OverrideAction (M3 Encore); BeforeMove (PS :311-321): a falsy result aborts with
    # moveThisTurnResult = that result (false / null), before PP and lastDamage
    hc = H.HookCtx.make(u, target, C.eff_move(move), relay=RS.R(RS.BOOL, 1))
    hc, st, rng = H.run_event("BeforeMove", st, dex, rng, hc, branches=H.dispatch(ids.HOOK_BEFOREMOVE), on=on_rmv)
    will = RS.truthy((hc.relay_t, hc.relay_v)) | bnc
    abort = on & ~will
    st, rng = LK.move_aborted(st, dex, rng, u, abort)                    # runEvent('MoveAborted') (PS :314)
    from vgcjax.effects import batch_utility as BU
    st, rng = BU.destinybond_move_aborted(st, dex, rng, u, abort)        # destinybond.condition.onMoveAborted
    from vgcjax.effects import batch_reactive as BR
    st, rng = BR.charge_aborted(st, dex, rng, u, move, abort)             # charge.onMoveAborted
    m = st.mons
    st = st.replace(mons=m.replace(move_this_turn_result=mset(m.move_this_turn_result, u, jnp.where(
        hc.relay_t == RS.NULL, S.MR_NULL, S.MR_FALSE), abort)))
    on = on & will
    # beforeMoveCallback (PS :328-333): Focus Punch lost focus -> 'cant', moveThisTurnResult false, return
    from vgcjax.effects import batch7c as B7C
    st, fp_cant = B7C.focuspunch_cant(st, u, move, on & ~bnc)
    m = st.mons
    st = st.replace(mons=m.replace(move_this_turn_result=mset(m.move_this_turn_result, u, S.MR_FALSE, fp_cant)))
    abort = abort | fp_cant
    on = on & ~fp_cant
    m = st.mons
    m = m.replace(last_damage=mset(m.last_damage, u, 0, on & ~bnc))
    slot = jnp.asarray(move_slot, I32)
    is_struggle = move == T.MOVE_STRUGGLE
    has_slot = (slot >= 0) & ~is_struggle
    pp_now = mget(m.pp, u)[jnp.clip(slot, 0, 3)].astype(I32)
    deduct = on & has_slot & ~locked                    # a locked move deducts no PP (PS :336-347)
    pp_new = mget(m.pp, u).at[jnp.clip(slot, 0, 3)].set(jnp.maximum(pp_now - 1, 0).astype(I8))
    used_new = mget(m.move_used, u).at[jnp.clip(slot, 0, 3)].set(True)
    m = m.replace(pp=mset(m.pp, u, pp_new, deduct & (pp_now > 0)), move_used=mset(m.move_used, u, used_new, deduct))
    nopp = on & ~bnc & ~is_struggle & ~locked & ~(has_slot & (pp_now > 0))
    go_rm = on & ~nopp
    m = m.replace(move_this_turn_result=mset(m.move_this_turn_result, u, S.MR_FALSE, nopp),
                  last_move=mset(m.last_move, u, move, go_rm & ~bnc),
                  last_move_target_loc=mset(m.last_move_target_loc, u, target_loc, go_rm & ~bnc),
                  move_this_turn=mset(m.move_this_turn, u, move, go_rm & ~bnc))
    # ---- useMove / useMoveInner
    m = m.replace(move_this_turn_result=mset(m.move_this_turn_result, u, S.MR_UNDEF, go_rm),
                  last_move_used=mset(m.last_move_used, u, move, go_rm))
    st = st.replace(mons=m)
    from vgcjax.effects import batch9a as B9A                  # runEvent('ModifyTarget'): Metal Burst
    target = B9A.metal_burst_target(st, u, move, target, go_rm & ~bnc)
    tt = dex.move_target[move]
    target = jnp.where(_in(tt, (T.TARGET_SELF, T.TARGET_ALLIES)), u, target)
    # HOOK(H3) ModifyType / ModifyMove
    alive = ~mget(m.fainted, u)
    # ModifyMove: Struggle adds '-activate' pokemon 'move: Struggle' (data/moves.ts:18220-18223)
    st = EV.emit(st, go_rm & is_struggle, EV.EV_ACTIVATE, actor=u, move=C.eff_move(move))
    # runEvent('ModifyType') (M3+), runEvent('ModifyMove', pokemon, target, move) (PS :494-495): frz defrost
    hc = H.HookCtx.make(u, target, C.eff_move(move))
    hc, st, rng = H.run_event("ModifyMove", st, dex, rng, hc, branches=H.dispatch(ids.HOOK_MODIFYMOVE), on=go_rm)
    # Mold Breaker onModifyMove: move.ignoreAbility -> breakable abilities of others suppressed while the move is active
    st = BR.mold_start(st, dex, u, move, go_rm & alive)
    # the choice items' onModifyMove: addVolatile('choicelock')
    from vgcjax.effects import disables as DS
    st, rng = DS.choice_lock(st, dex, rng, u, move, go_rm & ~is_struggle, bounced=bnc)
    a_type, a_bp, a_acc = modified_type_bp(st, dex, u, target, move, source_effect)
    m = st.mons                                    # lastMoveUsed is the ActiveMove: its type after ModifyType
    st = st.replace(mons=m.replace(last_move_used_type=mset(
        m.last_move_used_type, u, jnp.where(is_struggle, T.TYPE_TYPELESS, a_type).astype(I8), go_rm)))
    from vgcjax.effects import move_callbacks as MC
    # Stance Change onModifyMove (priority 1): an Aegislash using a damaging move (or King's Shield) changes to
    # Aegislash-Blade (Aegislash) -> formeChange (setSpecies, '-formechange' X forme: the traces show no '[from]',
    # i.e. formeChange's default source (battle.effect) is not the ability here; [C] scripts.ts:98-103)
    if opt_id("ABILITY_STANCECHANGE") > 0 and opt_id("SPECIES_AEGISLASHBLADE") > 0:
        from vgcjax.battle import switching as SW_
        sp = mget(st.mons.species, u).astype(I32)
        aeg = dex.species_base_species[sp] == T.SPECIES_AEGISLASH
        ks = move == opt_id("MOVE_KINGSSHIELD")
        want = jnp.where(ks, T.SPECIES_AEGISLASH, T.SPECIES_AEGISLASHBLADE)
        sc = go_rm & alive & (mget(st.mons.ability, u) == T.ABILITY_STANCECHANGE) & aeg & \
            ~mget(st.mons.transformed, u) & \
            ((dex.move_category[move] != T.CAT_STATUS) | ks) & (sp != want)          # PS :4527 || attacker.transformed
        st = SW_.set_species(st, dex, u, want, sc)
        st = EV.emit(st, sc, EV.EV_FORMECHANGE, actor=u, v1=want)
    # Curse onModifyMove (non-Ghost -> 'self'; Ghost at an ally / no target -> 'randomNormal' + getRandomTarget)
    from vgcjax.effects import batch8a as B8A
    target, rng = B8A.curse_modify_target(st, dex, rng, u, move, target, go_rm & alive)
    # Shell Side Arm onModifyMove: Physical + contact for the rest of the execution (the move's ModifyMove singleEvent)
    ssa_phys, rng = B9A.ssa_physical(st, rng, u, target, move, go_rm)
    dex = B9A.ssa_dex(dex, ssa_phys)
    # PS :500-503: ModifyMove changed move.target (Expanding Force) -> getRandomTarget: side.randomFoe, a
    # RANDOM_TARGET_NOMINAL don't-care draw (the printed target is not compared: harness/events.py); the engine takes
    # the first living foe, else foe.active[0]
    ef = go_rm & MC.expanding_force(st, u, move)
    foes_, fok_ = living_foes(st, u)
    foe0 = (1 - side_of(u)) * 4 + jnp.maximum(st.sides.active[1 - side_of(u), 0].astype(I32), 0)
    target = jnp.where(ef, jnp.where(fok_[0], foes_[0], jnp.where(fok_[1], foes_[1], foe0)), target)
    # PS :519-528: addMove('move', pokemon, move, target); no target -> [notarget] + '-fail'
    st = EV.emit_move(st, go_rm & alive, u, target, move)
    no_target = go_rm & alive & (target < 0)
    st = EV.attr_last_move(st, no_target, EV.F_NOTARGET)
    st = EV.emit(st, no_target, EV.EV_FAIL, actor=u)
    go_um = go_rm & alive & (target >= 0)
    targets, smart, rng, retgt, st = get_move_targets(st, dex, rng, u, move, target, go_um, mtype=a_type)
    st = EV.retarget_last_move(st, go_um & (retgt >= 0) & (targets[0] == retgt), retgt)  # PS getMoveTargets
    # PS :533-548: runEvent('DeductPP') over pressureTargets (Pressure), then deductPP(move, extraPP)
    from vgcjax.effects import abilities as AB
    extra = AB.pressure_extra_pp(st, dex, u, move, targets, go_um & has_slot & ~locked & ~bnc)   # sourceEffect
    m = st.mons
    pp_cur = mget(m.pp, u)[jnp.clip(slot, 0, 3)].astype(I32)
    m = m.replace(pp=mset(m.pp, u, mget(m.pp, u).at[jnp.clip(slot, 0, 3)].set(
        jnp.maximum(pp_cur - extra, 0).astype(I8)), (extra > 0) & (pp_cur > 0)))
    st = st.replace(mons=m)
    # PS :550-556: singleEvent('TryMove', move) (the charge moves' onTryMove; runEvent('TryMove'): no Reg M-C
    # handler); a falsy result returns it from useMoveInner (null: moveThisTurnResult null)
    st, rng, tm_null = LK.try_move(st, dex, rng, u, jnp.where(targets[0] >= 0, targets[0], target), move, go_um)
    from vgcjax.effects import moves_b2 as MB2
    st, ds_null = MB2.double_shock_try(st, u, move, go_um)
    tm_null = tm_null | ds_null
    st, pp_fail = BD.pollenpuff_try_move(st, u, jnp.where(targets[0] >= 0, targets[0], target), move,
                                         go_um & ~tm_null)              # Pollen Puff onTryMove (Heal Block): false
    # runEvent('TryMove', pokemon, target, move) (PS :552): Armor Tail (onFoeTryMove) -> false
    from vgcjax.effects import ability_reactions as AR
    st, at_fail = AR.armor_tail(st, dex, u, jnp.where(targets[0] >= 0, targets[0], target), move,
                                go_um & ~tm_null & ~pp_fail)
    at_fail = at_fail | pp_fail
    from vgcjax.effects import batch_passive as BP                     # Damp onAnyTryMove
    st, damp_fail = BP.damp(st, dex, u, move, go_um & ~tm_null & ~at_fail)
    go_um = go_um & ~tm_null & ~at_fail & ~damp_fail
    from vgcjax.effects import batch7a as B7A                          # metronome volatile onTryMove (priority -2)
    st = B7A.metronome_try_move(st, dex, u, move, go_um)
    side_field = _in(tt, (T.TARGET_ALL, T.TARGET_FOESIDE, T.TARGET_ALLYSIDE, T.TARGET_ALLYTEAM))
    has_t = targets[0] >= 0
    st = F.faint(st, u, go_um & (dex.move_selfdestruct[move] == 1))
    empty = go_um & ~side_field & ~has_t                                # PS :573-577
    st = EV.attr_last_move(st, empty, EV.F_NOTARGET)
    st = EV.emit(st, empty, EV.EV_FAIL, actor=u)
    # ---- trySpreadMoveHit / tryMoveHit preamble (PS :640-650, :885-894): singleEvent('Try', move, null, pokemon,
    #      target), singleEvent('PrepareHit', move, {}, target, pokemon), runEvent('PrepareHit') (M4 handlers)
    pre_on = go_um & has_t
    em = C.eff_move(move)
    hc = H.HookCtx.make(u, targets[0], em)
    hc, st, rng = CO.single_event(ids.HOOK_TRY, em, st, dex, rng, hc, pre_on, effect_range=CO.MOVE_RANGE)
    r_try = CO.event_result(hc)
    hc = H.HookCtx.make(targets[0], u, em)
    hc, st, rng = CO.single_event(ids.HOOK_PREPAREHIT, em, st, dex, rng, hc, pre_on & RS.truthy(r_try),
                                  effect_range=CO.MOVE_RANGE)
    r_pre = RS.where(RS.truthy(r_try), CO.event_result(hc), r_try)
    pre_ok = RS.truthy(r_pre)
    pre_fail_msg = pre_on & RS.is_false(r_pre)
    st = EV.emit(st, pre_fail_msg, EV.EV_FAIL, actor=u)
    st = EV.attr_last_move(st, pre_fail_msg, EV.F_STILL)
    pre_notfail = r_pre[0] == RS.NOTFAIL
    # runEvent('PrepareHit', pokemon, target, move): Protean / Libero onPrepareHit (effects/batch_copy.py)
    from vgcjax.effects import batch_copy as BC
    st = BC.protean(st, dex, u, move, jnp.where(is_struggle, T.TYPE_TYPELESS, a_type), pre_on & pre_ok)
    # ---- side / field moves: tryMoveHit -> TryHitSide / TryHitField (M4 handlers) -> moveHit(target): run below as
    #      one hit on targets[0] without the trySpreadMoveHit steps and the hit-loop tails (Exec.side)
    st, mb_side = AR.magic_bounce_side(st, dex, u, move, targets[0], pre_on & pre_ok & side_field &
                                       (tt == T.TARGET_FOESIDE))            # runEvent('TryHitSide') null
    from vgcjax.effects import batch9b as B9B
    st = B9B.soundproof_ally_try_hit_side(st, dex, targets[0], move, pre_on & pre_ok & side_field & ~mb_side &
                                          (tt != T.TARGET_ALL))
    side_on = pre_on & pre_ok & side_field & ~mb_side
    on_ts = go_um & has_t & ~side_field & pre_ok
    # ---- trySpreadMoveHit steps 0-4
    m = st.mons
    tv = (targets >= 0) & on_ts
    n_targets = jnp.sum(tv.astype(I32))
    spread = (n_targets > 1) & ~smart
    spread_hit = ((n_targets > 1) & ~smart) | (dex.move_spread_hit[move] == 1)        # PS :613 (before the steps)
    # 0 Invulnerability (PS :683-704): false -> smartTarget cleared silently, else '-miss' pokemon target ([miss] on
    #   the move line unless spreadHit); the target is dropped (a false result: atLeastOneFailure)
    from vgcjax.effects import locked as LK
    inv = tv & LK.semi_invulnerable(st, dex, u, targets, move)
    inv_msg = inv & ~smart
    for j in range(NT):
        st = EV.attr_last_move(st, inv_msg[j] & ~spread_hit, EV.F_MISS)
        st = EV.emit(st, inv_msg[j], EV.EV_MISS, actor=u, target=targets[j])
    smart = smart & ~jnp.any(inv)
    tv = tv & ~inv
    # 1 TryHit (PS :698-711): runEvent('TryHit', targets, pokemon, move), left to right; NOT_FAIL drops a target
    #   silently, false fails it; '-fail' when no target kept true and one returned false
    tv_th = tv
    th_t, th_v, st, rng = H.run_event_multi("TryHit", st, dex, rng, targets, tv, u, em, H.dispatch(ids.HOOK_TRYHIT))
    th = (th_t, th_v)
    # the abilities' TryHit (priority <= 1, after the dispatched protections), undispatched
    from vgcjax.effects import ability_reactions as AR
    th, st, rng, ff_acc = AR.try_hit(st, dex, rng, targets, tv, th, u, move,
                                     jnp.where(is_struggle, T.TYPE_TYPELESS, a_type))
    a_acc = jnp.where(ff_acc, 0, a_acc)                       # Flash Fire: move.accuracy = true
    th_msg = on_ts & ~jnp.any(tv & RS.truthy(th)) & jnp.any(tv & RS.is_false(th))
    st = EV.emit(st, th_msg, EV.EV_FAIL, actor=u)
    st = EV.attr_last_move(st, th_msg, EV.F_STILL)
    th_fail = tv & ~RS.hit_or_zero(th) & (th[0] != RS.NOTFAIL)
    tv = tv & RS.hit_or_zero(th)
    # PS :623-627: after each step, any `false` result (atLeastOneFailure) clears move.smartTarget; Protect /
    # Detect's onTryHit also clears it (silently) before returning NOT_FAIL (data/moves.ts protect.condition)
    smart = smart & ~jnp.any(th_fail) & ~jnp.any(tv_th & (th[0] == RS.NOTFAIL))
    carry = S.MoveCarry(u=u, move=move, targets=targets.astype(I32), tv=tv, smart=smart, spread=spread,
                        spread_hit=spread_hit, fail0=jnp.any(inv) | jnp.any(th_fail), a_type=a_type.astype(I32),
                        a_bp=jnp.asarray(a_bp, I32), a_acc=jnp.asarray(a_acc, I32), on=on, go_rm=go_rm, go_um=go_um,
                        has_t=has_t, side_field=side_field, on_ts=on_ts, side_on=side_on, pre_ok=pre_ok,
                        pre_notfail=pre_notfail, tm_null=tm_null, abort=abort, a_phys=ssa_phys)
    # PS runs a Magic Bounce reflection inside this TryHit, before the other targets' steps 2-5: with targets still
    # hit, the move is suspended here (its carry stashed); the reflection runs, then move_begin_back resumes it
    sc = st.scratch
    susp = on_ts & sc.bounce_pending & ~bp_entry & jnp.any(tv)
    st = st.replace(scratch=sc.replace(res_pending=sc.res_pending | susp,
                                       res=jax.tree_util.tree_map(lambda a, b_: jnp.where(susp, a, b_), carry, sc.res)))
    carry = carry.replace(on=on & ~susp, on_ts=on_ts & ~susp, tv=tv & ~susp, side_on=side_on & ~susp,
                          go_um=go_um & ~susp, go_rm=go_rm & ~susp)
    return st, rng, carry


def move_begin_back(st, dex, rng, cfg, carry, hit_key=0):
    """trySpreadMoveHit (:612-682) steps 2-5 and the hit-loop setup (ch/scripts.ts:426-461) from move_begin_front's
    carry (or a resumed one). Returns (st, rng)."""
    c = carry
    u, move, targets, tv, smart, spread, spread_hit = c.u, c.move, c.targets, c.tv, c.smart, c.spread, c.spread_hit
    a_type, a_bp, a_acc, on, go_rm, go_um, has_t = c.a_type, c.a_bp, c.a_acc, c.on, c.go_rm, c.go_um, c.has_t
    side_field, on_ts, side_on, pre_ok, pre_notfail, tm_null, abort = (c.side_field, c.on_ts, c.side_on, c.pre_ok,
                                                                       c.pre_notfail, c.tm_null, c.abort)
    from vgcjax.effects import batch9a as B9A                  # Shell Side Arm: Physical ActiveMove
    dex = B9A.ssa_dex(dex, c.a_phys & c.on)
    is_struggle = move == T.MOVE_STRUGGLE
    from vgcjax.effects import move_callbacks as MC
    m = st.mons
    # 2 type immunity
    # move.ignoreImmunity as exported is already resolved by PS's Move constructor (data value, else category ===
    # 'Status'; sim/dex-moves.ts:505): Thunder Wave keeps an explicit false
    ign = dex.move_ignore_immunity[move]
    from vgcjax.effects import batch9b as B9B                  # a Future Sight hit: moveData.ignoreImmunity false
    ign = B9B.future_ignore_immunity(st, ign)
    # Scrappy onModifyMove (priority -5): ignoreImmunity Normal / Fighting unless already true
    ignore = (ign == 1) | scrappy_ignores(st, u, a_type)
    mtype = jnp.where(is_struggle, T.TYPE_TYPELESS, a_type)
    t_types = mget(m.types, targets)                                              # [3, 2]
    flying = jnp.any(t_types == T.TYPE_FLYING, axis=-1)
    grounded = CO.is_grounded(st, targets)
    typed = jax.vmap(lambda tt_: TC.immune(dex, mtype, tt_))(t_types)
    imm = ~ignore & jnp.where(mtype == T.TYPE_GROUND, ~grounded, typed) & (mtype != T.TYPE_TYPELESS)
    # runImmunity(move, !smartTarget) messages (PS: sim/pokemon.ts:2276-2286): isGrounded null -> Levitate
    lev = (mtype == T.TYPE_GROUND) & ~flying & ~grounded & _in(mget(m.ability, targets), (
        T.ABILITY_LEVITATE, opt_id("ABILITY_EELEVATE")))                       # isGrounded() === null
    # '[from] ability: Levitate' -> F_LEVITATE; '[from] ability: Eelevate' -> v1 = the ability (oracle protocol.js)
    eel = lev & (mget(m.ability, targets) == opt_id("ABILITY_EELEVATE")) if opt_id("ABILITY_EELEVATE") > 0 else \
        jnp.zeros(NT, bool)
    eel_eff = T.ABILITY_BASE + opt_id("ABILITY_EELEVATE") - 1
    for j in range(NT):
        st = EV.emit(st, tv[j] & imm[j] & ~smart, EV.EV_IMMUNE, actor=targets[j],
                     flags=jnp.where(lev[j] & ~eel[j], EV.F_LEVITATE, 0), v1=jnp.where(eel[j], eel_eff, 0))
    fail_any = c.fail0 | jnp.any(tv & imm)                    # steps 0-1 false results (Invulnerability too)
    smart = smart & ~fail_any
    tv = tv & ~imm
    # 3 TryImmunity: powder vs Grass (getImmunity('powder')), move onTryImmunity (M3), Prankster vs Dark (M3)
    powder = mflag(dex, move, T.MF_POWDER)
    pimm = powder & (targets != u) & jax.vmap(
        lambda tt_: TC.status_immune(dex, ids.IMMUNITY_KEYS.index("powder"), tt_))(t_types)
    # Prankster (gen >= 7): a pranksterBoosted move of a Prankster user fails on non-ally Dark targets (PS :738-745)
    pr = MC.prankster_boosted(st, dex, u, move) & ~st.scratch.bounce_running & \
        (side_of(jnp.clip(targets, 0, 7)) != side_of(u)) & jax.vmap(
        lambda tt_: TC.status_immune(dex, ids.IMMUNITY_KEYS.index("prankster"), tt_))(t_types)
    pimm = pimm | (~pimm & pr)
    # move onTryImmunity: Endeavor (pokemon.hp < target.hp) -> '-immune'
    endv = (move == opt_id("MOVE_ENDEAVOR")) & ~(mget(m.hp, u) < mget(m.hp, jnp.clip(targets, 0, 7)))
    pimm = pimm | (~pimm & endv)
    # Worry Seed onTryImmunity: target.ability truant / insomnia -> false (effects/batch_copy.py)
    from vgcjax.effects import batch_copy as BC
    pimm = pimm | (~pimm & BC.worry_seed_immune(st, move, targets))
    # Leech Seed onTryImmunity (data/moves.ts:10231-10233): !target.hasType('Grass') -> '-immune'
    lsd = (move == opt_id("MOVE_LEECHSEED")) & jnp.any(t_types == T.TYPE_GRASS, axis=-1)
    pimm = pimm | (~pimm & lsd)
    from vgcjax.effects import batch7c as B7C                  # Octolock onTryImmunity: getImmunity('trapped')
    pimm = pimm | (~pimm & B7C.octolock_immune(st, move, targets))
    from vgcjax.effects import batch8a as B8A                  # Attract onTryImmunity: opposite genders
    pimm = pimm | (~pimm & B8A.try_immunity(st, move, targets, u))
    for j in range(NT):
        st = EV.emit(st, tv[j] & pimm[j], EV.EV_IMMUNE, actor=targets[j])            # PS :731, :745
    fail_any = fail_any | jnp.any(tv & pimm)
    smart = smart & ~fail_any
    tv = tv & ~pimm
    # 4 accuracy (its loop sets battle.activeTarget to each remaining target: the last one stays)
    jl = NT - 1 - jnp.argmax(tv[::-1])
    act_t = jnp.where(jnp.any(tv), targets[jl], -1)
    st, acc_ok, rng = accuracy_step(st, dex, rng, u, move, targets, tv, on_ts & jnp.any(tv), smart=smart,
                                    spread=spread_hit, acc_base=a_acc, hit_key=hit_key)
    acc_ok = jnp.where(tv, acc_ok, False)
    fail_any = fail_any | jnp.any(tv & ~acc_ok)
    smart = smart & ~jnp.any(tv & ~acc_ok)
    tv = tv & acc_ok
    # 5 BreakProtect (PS :817-841): breaksProtect removes protections from each remaining target
    st, rng = break_protect(st, dex, rng, u, move, targets, tv & (dex.move_breaks_protect[move] == 1))
    on_hl = on_ts & jnp.any(tv)
    # side / field move: a single moveHit on targets[0]
    tv = jnp.where(side_on, jnp.arange(NT) == 0, tv)
    on_hl = on_hl | side_on
    # ---- hit-loop setup (ch/scripts.ts:432-449)
    mh = dex.move_multihit[move]
    is_range = (mh[0] == 2) & (mh[1] == 5)
    from vgcjax.effects import batch7a as B7A
    sklink = B7A.skill_link(st, u)                       # Skill Link onModifyMove: multihit = multihit[1], no multiacc
    mkey = C.dkey(st, ids.DK_MULTIHIT_COUNT, actor=u, subject=C.eff_move(move))
    idx, rng = R.sample(rng, mkey, 20, active=on_hl & is_range & ~sklink)
    hits = jnp.where(is_range, jnp.where(sklink, mh[1], MULTIHIT_TABLE[idx]), jnp.where(mh[0] > 0, mh[0], 1)).astype(I32)
    hits = jnp.where(parental_bond(st, dex, u, move, spread_hit), 2, hits)       # move.multihit = 2
    hits = BD.beat_up_hits(st, u, move, hits)                                    # Beat Up onModifyMove
    hits = jnp.where(side_on, 1, hits)
    full = lambda v: jnp.full(NT, v, I32)  # noqa: E731
    new = S.Exec(in_move=jnp.asarray(True), u=u, move=move, targets=targets.astype(I32), tv=tv, spread=spread,
                 smart=smart, spread_hit=spread_hit, on_rm=on, go_rm=go_rm, go_um=go_um, has_t=has_t,
                 side_field=side_field, on_ts=on_ts, on_hl=on_hl, fail_any=fail_any, hits=hits, pre_ok=pre_ok,
                 pre_notfail=pre_notfail, side=side_on, tm_null=tm_null,
                 multiacc=(dex.move_multiaccuracy[move] == 1) & ~sklink, single=jnp.sum(tv.astype(I32)) == 1, h=jnp.int32(1),
                 hit_done=jnp.int32(1), stopped=~on_hl, null_damage=jnp.asarray(True), dt=full(RS.NUM), dv=full(0),
                 lt=full(RS.UNDEF), lv=full(0), sub_null=jnp.zeros(NT, bool), total=jnp.int32(0), mtype=a_type,
                 bp=a_bp, acc=a_acc,
                 act_t=act_t.astype(I32), phys=c.a_phys)
    return st.replace(exec=_exec_where(on | abort, new, st.exec)), rng


def move_hit(st, dex, rng, cfg):
    """One iteration of the Champions hit loop (ch/scripts.ts:462-527) for the move in st.exec. Returns (st, rng)."""
    ex = st.exec
    from vgcjax.effects import batch9a as B9A                  # Shell Side Arm: Physical ActiveMove
    dex = B9A.ssa_dex(dex, ex.phys & ex.in_move)
    live = ex.in_move & ~ex.stopped
    u, move, targets, tv, smart, h = ex.u, ex.move, ex.targets, ex.tv, ex.smart, ex.h
    m = st.mons
    go = live & (h <= ex.hits)
    any_false = jnp.any(RS.is_false((ex.dt, ex.dv)))
    alive = (targets >= 0) & (mget(m.hp, jnp.clip(targets, 0, 7)) > 0) & tv
    alive = alive | (ex.side & (targets >= 0) & tv)            # side moves: moveHit(targets[0]) (fainted foes too)
    go = go & ~any_false & jnp.any(alive)
    # [C] scripts.ts:462: a user put to sleep mid-move stops before hit 2+ (unless sleepUsable)
    asleep = (mget(m.status, u) == T.COND_SLP) & (dex.move_sleep_usable[move] != 1)
    go = go & ~((h > 1) & asleep)
    stopped = ex.stopped | (live & ~go)
    js = jnp.arange(NT)
    # [C] scripts.ts:465-470: smartTarget with > 1 target left: hit h uses targets[h-1]; else every hit takes them all
    smart = smart & (jnp.sum(tv.astype(I32)) > 1)
    cur_tv = jnp.where(smart, (js == h - 1) & tv, tv)
    # multiaccuracy re-roll for hits >= 2: float stage table -> exact rational bound
    t0 = jnp.where(smart, targets[jnp.clip(h - 1, 0, NT - 1)], targets[jnp.argmax(tv)])   # targetsCopy[0]
    a = ex.acc
    uw_u, uw_t0 = unaware(st, u, t0)
    bu = jnp.where(uw_t0, 0, jnp.clip(mget(m.boosts, u)[5].astype(I32), -6, 6))
    be = jnp.where(uw_u, 0, jnp.clip(mget(m.boosts, t0)[6].astype(I32), -6, 6))
    from vgcjax.effects import batch9c as B9C_il                      # Illuminate: ignoreEvasion
    be = jnp.where((dex.move_ignore_evasion[move] == 1) | (mget(m.ability, u) == opt_id("ABILITY_KEENEYE")) |
                   B9C_il.ignores_evasion(st, u), 0, be)
    num = a * jnp.where(bu > 0, 3 + bu, 3) * jnp.where(be < 0, 3 - be, 3)
    den = jnp.where(bu > 0, 3, 3 - bu) * jnp.where(be > 0, 3 + be, 3)
    akey = C.dkey(st, ids.DK_ACCURACY, actor=u, target=t0, subject=C.eff_move(move), hit=h)
    bound = (num + den - 1) // den   # r < num/den  <=>  r < ceil(num/den) for integer r
    # runEvent('ModifyAccuracy') after the stages ([C] scripts.ts:500): its final modify only applies to an integer
    # accuracy (a fractional one keeps the stage value)
    acc_on = go & ex.multiacc & (h > 1)
    ctx = MOD.Ctx(st, dex, tgt=t0[None], src=u[None], move=move, mtype=ex.mtype,
                  extra=dict(numeric=(a > 0)[None]))
    av, _, rng = MOD.run("ModifyAccuracy", ctx, rng, (num // den)[None], st.scratch.mulhook_ord.astype(I32)[None],
                         acc_on[None])
    bound = jnp.where((num % den == 0) & (a > 0), av[0], bound)
    st = C.mul_tick(st, 1, acc_on)
    from vgcjax.effects import moves_b2 as MB2
    acc_true = no_guard(st, u, t0) | MB2.glaive_rush_target(st, t0)           # [C] :505 runEvent('Accuracy')
    need_acc = go & ex.multiacc & (a > 0) & (h > 1) & ~acc_true
    ahit, rng = R.chance(rng, akey, bound, 100, active=need_acc)
    miss = need_acc & ~ahit
    stopped = stopped | miss
    go = go & ~miss
    # [C] scripts.ts:476-482: boolean smartTarget moves retarget the move line on hit 1 (-anim for later hits)
    st = EV.retarget_last_move(st, go & (h == 1) & (dex.move_smart_target[move] == 1) & (t0 >= 0), t0)
    from vgcjax.effects import volatiles as VO_                     # HIT_SUBSTITUTE -> targets[i] = null ([C] :350-352)
    sub_now = cur_tv & VO_.sub_blocks(st, dex, u, move, targets) & ~ex.side
    st, rng, (mt, mv) = spread_move_hit(st, dex, rng, cfg, u, move, targets, cur_tv, ex.spread & ~ex.side,
                                        jnp.where(ex.side, 0, h), go, side_mode=ex.side)
    all_false = ~jnp.any(~RS.is_false((mt, mv)) & cur_tv)
    from vgcjax.effects import berries as B
    st, rng = B.update(st, dex, rng, go & ~all_false)                   # [C] scripts.ts:536 eachEvent('Update')
    stopped = stopped | (go & all_false)
    go = go & ~all_false
    cnt = go & cur_tv
    v = jnp.where(RS.truthy((mt, mv)) & RS.is_num((mt, mv)), mv, 0)
    user_dead = mget(st.mons.hp, u) <= 0
    stopped = stopped | (go & user_dead & ex.single) | (live & (h >= ex.hits))
    new = ex.replace(dt=jnp.where(cnt, RS.NUM, ex.dt), dv=jnp.where(cnt, v, ex.dv),
                     total=ex.total + jnp.sum(jnp.where(cnt, v, 0)), null_damage=ex.null_damage & ~go,
                     lt=jnp.where(cnt, mt, ex.lt), lv=jnp.where(cnt, mv, ex.lv), hit_done=ex.hit_done + go.astype(I32),
                     sub_null=jnp.where(go, sub_now, ex.sub_null),
                     stopped=stopped, h=h + 1)
    return st.replace(exec=_exec_where(live, new, ex)), rng


def move_end(st, dex, rng, cfg):
    """The tails, in PS order, of the move in st.exec once its hits are done: hit loop (ch/scripts.ts:528-588),
    trySpreadMoveHit (:676-682), useMoveInner (:583-610), runMove (:381-418). Returns (st, rng)."""
    ex = st.exec
    from vgcjax.effects import batch9a as B9A                  # Shell Side Arm: Physical ActiveMove
    dex = B9A.ssa_dex(dex, ex.phys & ex.in_move)
    end = ex.in_move & ex.stopped
    u, move, targets, tv = ex.u, ex.move, ex.targets, ex.tv
    # ---- hit loop tail
    on = end & ex.on_hl & ~ex.side
    hit_count = ex.hit_done - 1
    all_fail = on & ((ex.hit_done == 1) | ex.null_damage)
    dt = jnp.where(all_fail, RS.BOOL, ex.dt)
    dv = jnp.where(all_fail, 0, ex.dv)
    run_rest = on & ~(ex.hit_done == 1)
    # destinybond.onFaint skips a futuremove effect (data/moves.ts:3502; Future Sight, effects/batch9b.py): no source
    st = F.resolve_faints(st, dex, run_rest, do_check_win=mget(st.mons.hp, u) <= 0,
                          move_src=jnp.where(mflag(dex, move, T.MF_FUTUREMOVE), -1, u))
    # [C] scripts.ts:545-549: '-hitcount' for multihit moves without a boolean smartTarget
    mh = dex.move_multihit[move]
    pb = parental_bond(st, dex, u, move, ex.spread_hit)
    st = EV.emit(st, run_rest & ((mh[0] > 0) | pb | BD.is_beat_up(move)) & (dex.move_smart_target[move] != 1) &
                 ~(pb & (hit_count == 1)), EV.EV_HITCOUNT, actor=targets[0], v1=hit_count)
    # applyRecoilDamage when move.totalDamage, or (PS dd7a835, sim/battle-actions.ts) Struggle with a target whose
    # damage[i] is 0 (its last hit result was not a nonzero number: damage[i] = md === true || !md ? 0 : md)
    # targetsCopy[i] truthy ([C] scripts.ts:642, before the smartTarget reset at :646-648): not set to false, nor to
    # null by a Substitute hit (whose own applyRecoilDamage the substitute condition already ran)
    zero_t = tv & ~RS.is_false((ex.lt, ex.lv)) & ~ex.sub_null & \
        ~(RS.is_num((ex.lt, ex.lv)) & (ex.lv != 0))
    sr = (dex.move_struggle_recoil[move] == 1) & jnp.any(zero_t) & ~ex.null_damage
    st = apply_recoil(st, dex, u, move, ex.total, run_rest & ((ex.total > 0) | sr))
    # gotAttacked / timesAttacked
    m = st.mons
    # [C] scripts.ts:560-565: only targets still in targetsCopy after the LAST hit (a substitute hit nulls it: not
    # counted) with a numeric moveDamage; then += hit - 1 (every hit, substitute ones included)
    num = run_rest & tv & (targets != u) & (ex.lt == RS.NUM) & ~(ex.sub_null & ~ex.smart)
    ta = mset_many(m.times_attacked, targets, mget(m.times_attacked, targets) + jnp.where(ex.smart, 1, hit_count), num)
    st = st.replace(mons=m.replace(times_attacked=ta))
    from vgcjax.effects import batch8b as B8B                           # gotAttacked: attackedBy (Avalanche)
    st = B8B.got_attacked(st, u, targets, run_rest & tv & (targets != u) & (ex.lt == RS.NUM) & (ex.lv > 0))
    from vgcjax.effects import batch9a as B9A
    st = B9A.got_attacked(st, u, targets, num, jnp.where(ex.sub_null, 0, ex.lv))   # attackedBy (Metal Burst)
    # [C] scripts.ts:569
    st = EV.emit(st, run_rest & (dex.move_ohko[move] > 0) & (mget(st.mons.hp, targets[0]) <= 0), EV.EV_OHKO)
    # [C] scripts.ts:571-577: afterMoveSecondaryEvent(targets) when some damage[i] is truthy or 0
    #   (singleEvent on the move: M3; runEvent('AfterMoveSecondary', targets, pokemon, move))
    some = run_rest & jnp.any(RS.hit_or_zero((dt, dv)) & tv)
    from vgcjax.effects import berries as B
    st, rng = B.update(st, dex, rng, some)                              # [C] scripts.ts:573 eachEvent('Update')
    # targetsCopy entries not set to false / null (substitute) by the last hit; smartTarget resets it ([C] :555-557)
    still = tv & ~RS.is_false((ex.lt, ex.lv)) & ~(ex.sub_null & ~ex.smart)
    # runEvent('AfterMoveSecondary', targets) is one event: its handlers run by holder speed across the targets
    # (e.g. two Eject Buttons: the faster one switches, the other sees switchFlag; speed ties: unrecorded random order)
    spe_t = jnp.where(targets >= 0, mget(st.mons.speed, jnp.clip(targets, 0, 7)).astype(I32), -1)
    order = jnp.argsort(-spe_t, stable=True)
    for jj in range(NT):
        j = order[jj]
        hc = H.HookCtx.make(targets[j], u, C.eff_move(move))
        hc, st, rng = H.run_event("AfterMoveSecondary", st, dex, rng, hc,
                                  branches=H.dispatch(ids.HOOK_AFTERMOVESECONDARY),
                                  on=some & still[j] & (targets[j] >= 0))
        from vgcjax.effects import batch_reactive as BR                 # Berserk onAfterMoveSecondary
        st = BR.berserk_after_move_secondary(st, dex, targets[j], u, move, ex, some & still[j] & (targets[j] >= 0))
    from vgcjax.effects import batch7b as B7B                            # Pickpocket / Red Card (priority 0)
    st, rng = B7B.after_move_secondary(st, dex, rng, targets, u, move, some & still)
    # [C] scripts.ts:577-584: runEvent('EmergencyExit') per target with a numeric damage and hp: the hp before the
    # move = hurtThisTurn + damage (one target: move.totalDamage)
    from vgcjax.effects import ability_reactions as AR
    single_t = jnp.sum(tv.astype(I32)) == 1
    for j in range(NT):
        t = targets[j]
        cur = jnp.where(single_t, ex.total, dv[j])
        ht = mget(st.mons.hurt_this_turn, jnp.clip(t, 0, 7)).astype(I32)
        orig = jnp.maximum(ht, 0) + cur
        st = AR.emergency_exit(st, t, orig, run_rest & tv[j] & (dt[j] == RS.NUM) & (t >= 0) &
                               (mget(st.mons.hp, jnp.clip(t, 0, 7)) > 0))
    # ---- trySpreadMoveHit tail (a failed preamble returns `hitResult === NOT_FAIL`, PS :645-650)
    on_ts = end & ex.on_ts
    kept = RS.hit_or_zero((dt, dv)) & tv
    fail_any = ex.fail_any | jnp.any(tv & RS.is_false((dt, dv)))
    res = jnp.where(ex.pre_ok, jnp.any(kept), ex.pre_notfail)
    set_null = on_ts & ~res & ~fail_any
    # PS :679-680: attrLastMove('[spread] ' + hit slots)
    slots = jnp.int32(0)
    for j in range(NT):
        t = targets[j]
        slots = slots | jnp.where(kept[j], 1 << jnp.clip(side_of(t) * 2 + position(st, t), 0, 3), 0)
    st = EV.attr_last_move(st, on_ts & ex.spread_hit, EV.F_SPREAD, v1=slots)
    # ---- useMoveInner tail (side/field moves: tryMoveHit, M3)
    go = end & ex.go_um
    # tryMoveHit: moveHit's damage[0] (true -> undefined): truthy, 0 or undefined is a success (PS :569-572)
    sd_r = (ex.lt[0], ex.lv[0])
    side_result = ex.side & (ex.hit_done > 1) & (RS.truthy(sd_r) | ((sd_r[0] == RS.NUM) & (sd_r[1] == 0)) |
                                                 (sd_r[0] == RS.UNDEF))
    result = go & ((ex.has_t & ~ex.side_field & res) | (ex.side_field & side_result))
    # PS :589-594: !moveResult -> singleEvent('MoveFail', move): Steel Beam
    from vgcjax.effects import moves_b2 as MB2
    st, rng = MB2.steel_beam_fail(st, dex, rng, u, move, go & ex.has_t & ~result)
    st, rng = BD.crash_damage(st, dex, rng, u, move, go & ex.has_t & ~result)       # High Jump Kick
    # selfBoost (Scale Shot) on success
    st, _ = boost(st, u, dex.move_selfboost[move], result & jnp.any(dex.move_selfboost[move] != 0), source=u,
                  simple=True)                                                    # self-sourced
    st = F.faint(st, u, go & (mget(st.mons.hp, u) <= 0))
    # runEvent('AfterMoveSecondarySelf', pokemon, target, move) on success (PS :600-603): Life Orb (MoveFail,
    # EmergencyExit: M4)
    from vgcjax.effects import items as IT
    lo_hp = mget(st.mons.hp, u).astype(I32)
    from vgcjax.effects import move_callbacks as MC_
    sup = MC_.sheer_force(st, dex, u, move)[0]                         # PS :600 !battle.suppressingSecondaries()
    sup = sup | mflag(dex, move, T.MF_FUTUREMOVE)                      # PS :600 && !move.flags['futuremove']
    # singleEvent('AfterMoveSecondarySelf', move) first (PS :606): Order Up (Reg M-D, effects/batch_md.py)
    from vgcjax.effects import batch_md as BMD
    if BMD.CMD and opt_id("MOVE_ORDERUP") > 0:
        st = BMD.order_up(st, dex, u, result & ~sup & (move == opt_id("MOVE_ORDERUP")))
    # Magician (priority 0) before Life Orb (-1); a stolen item's handler was not collected (the user held none)
    from vgcjax.effects import batch_reactive as BR
    st, rng, stole = BR.magician(st, dex, rng, u, move, targets, kept, result & ~sup)
    from vgcjax.effects import batch9b as B9B                          # a Future Sight hit: Life Orb regardless
    st, rng = IT.life_orb_recoil(st, dex, rng, u, -1, move, (result & ~sup & ~stole) | B9B.future_lifeorb(st, end))
    st = B9B.future_restore(st, end)              # futuremove.onEnd: the parked ability / item return at once
    from vgcjax.effects import batch8b as B8B                           # Shell Bell (priority -1)
    st, rng = B8B.shell_bell(st, dex, rng, u, ex.total, result & ~sup & ~stole)
    # PS :600-605: runEvent('EmergencyExit', pokemon) after AfterMoveSecondarySelf (not vs itself, not Status)
    from vgcjax.effects import ability_reactions as AR
    st = AR.emergency_exit(st, u, lo_hp, result & ~sup & (targets[0] != u) & (dex.move_category[move] != T.CAT_STATUS))
    set_null = set_null & go & ex.has_t
    # ---- runMove tail. A Magic Bounce recorded during this move: the reflected move runs next (useMove) and this
    #      tail waits for it (stashed); at the reflected move's end the useMove wrapper sets the holder's
    #      moveThisTurnResult, then the stashed tail runs
    go_rm = end & ex.go_rm
    sc = st.scratch
    defer = end & sc.bounce_pending & ~sc.bounce_running
    bdone = end & sc.bounce_running
    m = st.mons
    mr = jnp.where(set_null | ex.tm_null, S.MR_NULL, jnp.where(result, S.MR_TRUE, S.MR_FALSE))
    m = m.replace(move_this_turn_result=mset(m.move_this_turn_result, u, mr, go_rm & bdone))      # useMove wrapper
    st = st.replace(mons=m, scratch=sc.replace(
        orig_u=jnp.where(defer, u, sc.orig_u).astype(I8), orig_move=jnp.where(defer, move, sc.orig_move).astype(I16),
        orig_t0=jnp.where(defer, targets[0], sc.orig_t0).astype(I8),
        orig_mr=jnp.where(defer, mr, sc.orig_mr).astype(I8), orig_result=jnp.where(defer, result, sc.orig_result),
        orig_go_rm=jnp.where(defer, go_rm, sc.orig_go_rm), orig_on_rm=jnp.where(defer, end & ex.on_rm, sc.orig_on_rm),
        bounce_running=sc.bounce_running & ~bdone,
        res_hit=jnp.where(bdone, jnp.where(ex.on_hl, jnp.maximum(ex.hit_done - 1, 0), 0), sc.res_hit).astype(I8)))
    sc = st.scratch
    # a move suspended in step 1 resumes next (move_begin_back) and runs its own tails: nothing stashed
    resumes = bdone & sc.res_pending
    tu = jnp.where(bdone, sc.orig_u.astype(I32), u)
    tmove = jnp.where(bdone, sc.orig_move.astype(I32), move)
    tt0 = jnp.where(bdone, sc.orig_t0.astype(I32), targets[0])
    tmr = jnp.where(bdone, sc.orig_mr, mr)
    tres = jnp.where(bdone, sc.orig_result, result)
    tgo = jnp.where(bdone, sc.orig_go_rm & ~resumes, go_rm & ~defer)
    ton = jnp.where(bdone, sc.orig_on_rm & ~resumes, end & ex.on_rm & ~defer)
    m = st.mons
    st = st.replace(mons=m.replace(move_this_turn_result=mset(m.move_this_turn_result, tu, tmr, tgo)),
                    meta=st.meta.replace(last_successful_move=jnp.where(
                        tgo, jnp.where(tres, tmove, 0), st.meta.last_successful_move).astype(I16)))
    # singleEvent('AfterMove', move) (no Reg M-C handler); runEvent('AfterMove', pokemon, target, move): White Herb
    # (onAnyAfterMove); then resolveFaints() + checkWin()
    hc = H.HookCtx.make(tu, tt0, C.eff_move(tmove))
    hc, st, rng = H.run_event("AfterMove", st, dex, rng, hc, branches=H.dispatch(ids.HOOK_AFTERMOVE), on=tgo)
    st = F.resolve_faints(st, dex, ton)
    st = F.check_win(st, -1, ton)
    st = BR.mold_end(st, end)                       # clearActiveMove (sim/battle.ts:2874): Mold Breaker ends
    return st.replace(exec=ex.replace(in_move=ex.in_move & ~end)), rng


def apply_recoil(st, dex, u, move, total, on):
    """PS: sim/battle-actions.ts:1435-1453 applyRecoilDamage."""
    m = st.mons
    struggle = dex.move_struggle_recoil[move] == 1
    rn = dex.move_recoil[move, 0].astype(I32)
    rd = jnp.maximum(dex.move_recoil[move, 1].astype(I32), 1)
    maxhp = mget(m.maxhp, u).astype(I32)
    mind = dex.move_mind_blown_recoil[move] == 1                       # Steel Beam: round(maxhp / 2), [from] the move
    rec = jnp.where(struggle, jnp.maximum((2 * maxhp + 4) // 8, 1), jnp.where(
        mind, (maxhp + 1) // 2, jnp.maximum((2 * total * rn + rd) // (2 * rd), 1)))
    has = struggle | (rn > 0) | mind
    # Rock Head onDamage: recoil (not Struggle's) -> null
    rock = ~struggle & ~mind & (mget(m.ability, u) == opt_id("ABILITY_ROCKHEAD"))
    from vgcjax.effects import batch7b as B7B                           # Magic Guard onDamage: recoil / Steel Beam
    rock = rock | (~struggle & B7B.magic_guard(st, u))
    m = st.mons
    on = jnp.asarray(on) & has & ~rock & (mget(m.hp, u) > 0)
    # struggle: directDamage (no Damage event); recoil: battle.damage(..., 'recoil') -> spreadDamage (HOOK H21)
    on = on & mget(m.is_active, u)
    hp_before = mget(m.hp, u).astype(I32)
    from vgcjax.effects import batch_reactive as BR                    # runEvent('Damage') (not Struggle's recoil)
    st = BR.berserk_damage(st, jnp.asarray(u, I32)[None], (on & ~struggle)[None], True)
    st, dealt = F.damage(st, u, rec, on)
    st = EV.emit_hp(st, on & ~mind, EV.EV_DAMAGE, u, flags=EV.F_RECOIL)  # '[from] Recoil' / '[from] recoil'
    st = EV.emit_hp(st, on & mind, EV.EV_DAMAGE, u, move=C.eff_move(move), flags=EV.F_FROM)
    m = st.mons
    st = st.replace(mons=m.replace(hurt_this_turn=mset(m.hurt_this_turn, u, mget(m.hp, u), on & ~struggle & (dealt != 0))))
    from vgcjax.effects import ability_reactions as AR
    return AR.emergency_exit(st, u, hp_before, on)                     # PS :1450
