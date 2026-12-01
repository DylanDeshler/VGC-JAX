"""PublicEvents (03 §4.7): what the PS protocol shows players, one i16 record per protocol line.

Record = [t, kind, actor, target, move, v1, v2, flags]; refs are side*4 + brought index (-1 = none); HP values are
the PS Champions public percentage (sim/pokemon.ts getHealth; env/obs.py hp_public) with its colour code. Kinds and
fields (PS protocol line -> record):

  SWITCH     |switch| / |drag|          actor, move = [from] move, v1/v2 = hp pct/colour, flags F_DRAG
  MOVE       |move|                     actor, target (as printed), move, v1 = [spread] slot bits (side*2+pos),
                                        flags F_MISS / F_NOTARGET / F_SPREAD / F_STILL (attrLastMove)
  DAMAGE     |-damage|                  target = the damaged mon (in `actor`), v1/v2 hp, flags F_RECOIL
  HEAL       |-heal|                    actor, target = [of] (drain), v1/v2 hp, flags F_DRAIN
  CRIT / SUPEREFFECTIVE / RESISTED      actor = target mon; v1 = min(|typeMod|, 2) ([C] scripts.ts:270-277)
  IMMUNE     |-immune|                  actor, flags F_LEVITATE ([from] ability: Levitate) / F_OHKO
  MISS       |-miss|                    actor = user, target
  FAIL       |-fail|                    actor, flags F_HEAL ('-fail', target, 'heal')
  BOOST      |-boost| / |-unboost|      actor, v1 = stat (atk def spa spd spe accuracy evasion), v2 = amount,
                                        flags F_UNBOOST
  FAINT      |faint|                    actor
  HITCOUNT   |-hitcount|                actor = targets[0], v1 = hits
  OHKO       |-ohko|
  TURN       |turn|                     v1 = turn
  ACTIVATE   |-activate| X|effect         actor, move = effect EffectId (Struggle, confusion, ...)
  STATUS     |-status| X|s [from]          actor, move = status EffectId, v1 = [from] EffectId, flags F_FROM_*
  CURESTATUS |-curestatus| X|s [msg]       actor, move = status EffectId, flags F_MSG / F_SILENT
  CANT       |cant| X|reason               actor, move = reason EffectId (status / condition / move)
  START/END  |-start| / |-end| X|effect    actor, move = effect EffectId, v1 = [from] EffectId, flags
  SINGLETURN |-singleturn| X|effect        actor, move = effect EffectId (Protect, Wide Guard, ...)
  SIDESTART/SIDEEND |-sidestart| side|eff  actor = side (0 / 1), move = effect EffectId
  FIELDSTART/FIELDEND |-fieldstart| eff   move = effect EffectId, target = [of] ref (-1 none)
  PREPARE    |-prepare| X|move             actor, move = MoveId (a charge move's first turn)
  MUSTRECHARGE |-mustrecharge| X         actor
  FIELDACTIVATE |-fieldactivate| effect   move = effect EffectId
  SINGLEMOVE |-singlemove| X|effect        actor, move = effect EffectId
  CLEARNEGATIVEBOOST |-clearnegativeboost| X   actor
  TRANSFORM  |-transform| X|Y [from]      actor, target = Y, move = [from] EffectId (Imposter; -1 none)
  COPYBOOST  |-copyboost| X|Y [from]      actor, target = Y, move = [from] EffectId (Psych Up)
  SWAP       |swap| X|pos [from]          actor, v1 = new position, move = [from] effect EffectId (Ally Switch)
  ZBROKEN    |-zbroken| X                  actor ([C] modifyDamage: a protection bypassed by Piercing Drill)
  REPLACE    |replace| X|details          actor, v1 = SpeciesId (Illusion ends)
  SETHP      |-sethp| X|hp [from]          actor, v1/v2 hp, move = [from] EffectId, flags F_SETHP_SILENT (Pain Split)
  CLEARBOOST |-clearboost| X               actor (Clear Smog: effects/batch9a.py)
Protocol lines name a mon through PS Pokemon.toString: under Illusion its disguise (Events.alias remaps every ref).
"""
from __future__ import annotations

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from vgcjax.battle import state as S
from vgcjax.battle.util import mget

I16, I32 = jnp.int16, jnp.int32
KINDS = ("NONE", "SWITCH", "MOVE", "DAMAGE", "HEAL", "CRIT", "SUPEREFFECTIVE", "RESISTED", "IMMUNE", "MISS", "FAIL",
         "BOOST", "FAINT", "HITCOUNT", "OHKO", "TURN", "ACTIVATE", "STATUS", "CURESTATUS", "CANT", "START", "END", "SINGLETURN", "SIDESTART", "SIDEEND",
         "FIELDSTART", "FIELDEND", "WEATHER", "ABILITY", "ITEM", "BLOCK", "SETBOOST", "ENDITEM", "MEGA", "DETAILSCHANGE", "CLEARALLBOOST",
         "PREPARE", "MUSTRECHARGE", "FIELDACTIVATE", "SINGLEMOVE", "CLEARNEGATIVEBOOST", "FORMECHANGE", "TRANSFORM",
         "COPYBOOST", "SWAP", "ZBROKEN", "REPLACE", "SETHP", "CLEARBOOST")
(EV_NONE, EV_SWITCH, EV_MOVE, EV_DAMAGE, EV_HEAL, EV_CRIT, EV_SUPER, EV_RESIST, EV_IMMUNE, EV_MISS, EV_FAIL, EV_BOOST,
 EV_FAINT, EV_HITCOUNT, EV_OHKO, EV_TURN, EV_ACTIVATE, EV_STATUS, EV_CURESTATUS, EV_CANT, EV_START,
 EV_END, EV_SINGLETURN, EV_SIDESTART, EV_SIDEEND, EV_FIELDSTART, EV_FIELDEND, EV_WEATHER, EV_ABILITY, EV_ITEM, EV_BLOCK, EV_SETBOOST, EV_ENDITEM, EV_MEGA, EV_DETAILSCHANGE, EV_CLEARALLBOOST,
 EV_PREPARE, EV_MUSTRECHARGE, EV_FIELDACTIVATE, EV_SINGLEMOVE, EV_CLEARNEGATIVEBOOST, EV_FORMECHANGE, EV_TRANSFORM,
 EV_COPYBOOST, EV_SWAP, EV_ZBROKEN, EV_REPLACE, EV_SETHP, EV_CLEARBOOST) = range(len(KINDS))
# kinds whose `move` field holds an EffectId (move / ability / item / condition) rather than a MoveId
EFFECT_KINDS = ("DAMAGE", "HEAL", "STATUS", "CURESTATUS", "CANT", "FAIL", "ACTIVATE", "START", "END", "SINGLETURN", "SIDESTART", "SIDEEND",
         "FIELDSTART", "FIELDEND", "WEATHER", "ABILITY", "ITEM", "IMMUNE", "BLOCK", "SETBOOST", "ENDITEM", "MEGA",
         "FIELDACTIVATE", "SINGLEMOVE", "FORMECHANGE", "TRANSFORM", "COPYBOOST", "SWAP", "SETHP")
F_DRAG = 1
F_MISS, F_NOTARGET, F_SPREAD, F_STILL = 1, 2, 4, 8
F_RECOIL = 1
F_FROM = 2                       # DAMAGE / HEAL: '[from] <effect>' (effect in `move`)
F_DRAIN = 1
F_LEVITATE, F_OHKO = 1, 2
F_HEAL = 1                       # FAIL: ('-fail', target, 'heal')
F_FAIL_UNBOOST = 4               # FAIL: ('-fail', target, 'unboost', [stat] (v2, -1 none), '[from] ability: X' (v1))
F_FAILSTATUS = 2                 # FAIL: ('-fail', target, <status>) (status in `move`)
F_UNBOOST = 1
F_FROM_MOVE, F_FROM_ABILITY, F_FROM_ITEM = 1, 2, 4   # STATUS: '[from] move: / ability: / item:' (effect in v1)
F_FATIGUE = 8                    # START: '[fatigue]'
F_MSG, F_SILENT, F_FROM_MOVE_CURE = 1, 2, 4   # CURESTATUS: '[msg]' / '[silent]' / '[from] move: X' (move in v1)
F_BOOST = 1                      # ABILITY: '-ability' pokemon X 'boost' (ability in `move`)
F_SETHP_SILENT = 1               # SETHP: '[silent]'
F_EAT, F_WEAKEN = 1, 2           # ENDITEM: '[eat]' / '[weaken]' (item in `move`)
F_UPKEEP = 1                     # WEATHER: '[upkeep]' (weather in `move`, -1 = 'none'; '[from] ability:' -> F_FROM_ABILITY)


_ENABLED = [True]


@contextlib.contextmanager
def enabled(flag: bool):
    """Trace-time switch (EngineConfig.events): with False every emit / patch below is the identity."""
    old = _ENABLED[0]
    _ENABLED[0] = bool(flag)
    try:
        yield
    finally:
        _ENABLED[0] = old


def hp_public(hp, maxhp):
    """PS Champions getHealth: pct = floor(100 hp / maxhp) || 1 (0 if fainted); colour at 20 / 50 only:
    1 if above the boundary ('y' at 20, 'g' at 50 suffix), else 2."""
    hp = jnp.asarray(hp, I32)
    maxhp = jnp.maximum(jnp.asarray(maxhp, I32), 1)
    pct = jnp.where(hp > 0, jnp.maximum((100 * hp) // maxhp, 1), 0)
    above = jnp.where(pct == 20, hp * 5 > maxhp, jnp.where(pct == 50, hp * 2 > maxhp, False))
    colour = jnp.where((pct == 20) | (pct == 50), jnp.where(above, 1, 2), 0)
    return pct, colour


def alias(st: S.State, ref):
    """The ref a protocol line shows for `ref`: PS Pokemon.toString uses pokemon.illusion's name (Illusion)."""
    ref = jnp.asarray(ref, I32)
    a = st.events.alias.astype(I32)[jnp.clip(ref, 0, 7)]
    return jnp.where((ref >= 0) & (ref < 8) & (a >= 0), a, ref)


def flush_alias(st: S.State) -> S.State:
    """Apply the Illusion alias table to the records written since the last flush (actor column, except SIDESTART /
    SIDEEND whose actor is a side, and target column). Called before every alias change (effects/batch_forme.py
    _set_alias) and at the end of each step, so every record shows the alias in force when it was written; batching
    it here instead of in emit keeps the traced program small (emit has ~45k call sites)."""
    if not _ENABLED[0]:
        return st
    ev = st.events
    j = jnp.arange(S.NE)
    absolute = ev.count - 1 - (ev.count - 1 - j) % S.NE          # absolute index currently stored in slot j
    pend = (absolute >= ev.fin) & (absolute < ev.count) & (absolute >= 0)
    buf = ev.buf.astype(I32)
    side_kind = (buf[:, 1] == EV_SIDESTART) | (buf[:, 1] == EV_SIDEEND)
    actor = jnp.where(pend & ~side_kind, alias(st, buf[:, 2]), buf[:, 2])
    target = jnp.where(pend, alias(st, buf[:, 3]), buf[:, 3])
    buf = buf.at[:, 2].set(actor).at[:, 3].set(target).astype(I16)
    return st.replace(events=ev.replace(buf=buf, fin=ev.count))


def emit(st: S.State, on, kind, actor=-1, target=-1, move=0, v1=0, v2=0, flags=0) -> S.State:
    """Append a record (raw refs; flush_alias applies Illusion aliases in a batch)."""
    if not _ENABLED[0]:
        return st
    ev = st.events
    rec = _pack(st.meta.turn, kind, actor, target, move, v1, v2, flags)
    # one-hot select instead of a dynamic-index scatter: elementwise, so it vectorises under vmap (CPU scatter is serial)
    hot = lax.eq(_IOTA_NE, lax.broadcast(lax.bitwise_and(ev.count, np.int32(S.NE - 1)), (S.NE,)))
    if on is not True:
        on = jnp.asarray(on)
        hot = lax.bitwise_and(hot, lax.broadcast(on, (S.NE,)))
    buf = lax.select(lax.broadcast_in_dim(hot, (S.NE, 8), (0,)), lax.broadcast(rec, (S.NE,)), ev.buf)
    inc = np.int32(1) if on is True else lax.convert_element_type(on, I32)
    return st.replace(events=ev.replace(buf=buf, count=ev.count + inc))


def emit_many(st: S.State, on, kind, actor=-1, target=-1, move=0, v1=0, v2=0, flags=0) -> S.State:
    """Append up to n records in index order where on[j] (each field a scalar or an [n] vector): exactly the records,
    order and ring contents of n sequential emit() calls, written with one vectorised select. Records a sequential
    run would overwrite within the call (more than NE of them) are dropped first, so ring slots never collide."""
    if not _ENABLED[0]:
        return st
    fields = (st.meta.turn, kind, actor, target, move, v1, v2, flags)
    n = max(int(np.shape(x)[0]) if np.ndim(x) else 1 for x in fields + (on,))
    cols = []
    for x in fields:
        if isinstance(x, (int, np.integer, bool)):
            cols.append(np.full((n,), x, np.int16))
            continue
        x = jnp.asarray(x)
        if x.dtype != I16:
            x = lax.convert_element_type(x, I16)
        cols.append(lax.broadcast(x, (n,)) if x.ndim == 0 else x)
    rec = jnp.stack([jnp.asarray(c) for c in cols], axis=1)                       # [n, 8]
    ev = st.events
    on = jnp.broadcast_to(jnp.asarray(on), (n,))
    oni = on.astype(I32)
    rank = jnp.cumsum(oni) - oni                                                   # records before j in this call
    tot = jnp.sum(oni)
    keep = on & (tot - rank <= S.NE)                                               # the last NE records survive
    slot = lax.bitwise_and(ev.count + rank, np.int32(S.NE - 1))
    hot = (slot[:, None] == _IOTA_NE[None, :]) & keep[:, None]                     # [n, NE]
    new = jnp.sum(jnp.where(hot[:, :, None], rec[:, None, :], jnp.zeros((), I16)), axis=0, dtype=I16)
    buf = jnp.where(jnp.any(hot, axis=0)[:, None], new, ev.buf)
    return st.replace(events=ev.replace(buf=buf, count=ev.count + tot))


_IOTA_NE = np.arange(S.NE, dtype=np.int32)
assert S.NE & (S.NE - 1) == 0, "PublicEvents ring size must be a power of two (emit masks the index)"


def _pack(*fields):
    """i16[8] record from scalars: Python ints stay constants; traced values cost one convert + one reshape each."""
    if all(not isinstance(x, jax.Array) or not isinstance(x, jax.core.Tracer) for x in fields) and \
            all(isinstance(x, (int, np.integer)) for x in fields):
        return jnp.asarray(np.asarray(fields, np.int16))
    parts = []
    for x in fields:
        if isinstance(x, (int, np.integer, bool)):
            parts.append(np.asarray([x], np.int16))
        else:
            x = jnp.asarray(x)
            if x.dtype != I16:
                x = lax.convert_element_type(x, I16)
            parts.append(lax.reshape(x, (1,)))
    return lax.concatenate([jnp.asarray(p) for p in parts], 0)


def emit_hp(st: S.State, on, kind, ref, target=-1, move=0, flags=0) -> S.State:
    """A record carrying `ref`'s current public HP (SWITCH / DAMAGE / HEAL)."""
    pct, colour = hp_public(mget(st.mons.hp, ref), mget(st.mons.maxhp, ref))
    return emit(st, on, kind, actor=ref, target=target, move=move, v1=pct, v2=colour, flags=flags)


def emit_move(st: S.State, on, actor, target, move) -> S.State:
    """PS: sim/battle-actions.ts:519 addMove('move', pokemon, movename, target); remembered for attrLastMove."""
    if not _ENABLED[0]:
        return st
    idx = st.events.count
    st = emit(st, on, EV_MOVE, actor=actor, target=target, move=move)
    ev = st.events
    return st.replace(events=ev.replace(last_move=jnp.where(jnp.asarray(on), idx, ev.last_move)))


def attr_last_move(st: S.State, on, or_flags=0, v1=None) -> S.State:
    """PS: sim/battle.ts:3181-3197 attrLastMove: annotate the last MOVE record; [still] also blanks its target.
    Attributes are appended: a second '[spread]' tag (a move resumed after a Magic Bounce reflection annotates the
    reflection's line) leaves the first one, which the PublicEvents reducer reads, in place."""
    if v1 is not None and _ENABLED[0] and (or_flags & F_SPREAD):
        ev = st.events
        rec = ev.buf[jnp.maximum(ev.last_move, 0) % S.NE]
        had = (ev.last_move >= 0) & ((rec[7] & F_SPREAD) != 0)
        v1 = jnp.where(had, rec[5], jnp.asarray(v1, I16))
    return patch(st, st.events.last_move, on, or_flags, v1, target=-1 if or_flags & F_STILL else None)


def anim_last_move(st: S.State, on) -> S.State:
    """PS addMove('-anim', ...): an unrecorded line becomes battle.lastMoveLine, so later attrLastMove calls no
    longer reach the MOVE record."""
    if not _ENABLED[0]:
        return st
    ev = st.events
    return st.replace(events=ev.replace(last_move=jnp.where(jnp.asarray(on), -1, ev.last_move)))


def retarget_last_move(st: S.State, on, target) -> S.State:
    """PS: sim/battle.ts:3199-3204 retargetLastMove."""
    return patch(st, st.events.last_move, on, target=target)


def patch(st: S.State, idx, on, or_flags=0, v1=None, target=None) -> S.State:
    """OR flags into (and optionally set v1 / target of) the record at absolute index `idx`, if still in the ring."""
    if not _ENABLED[0]:
        return st
    ev = st.events
    idx = jnp.asarray(idx, I32)
    on = jnp.asarray(on) & (idx >= 0) & (idx > ev.count - 1 - S.NE)
    hot = ((jnp.arange(S.NE) == idx % S.NE) & on)[:, None]
    col = jnp.arange(8)[None, :]
    buf = ev.buf
    buf = jnp.where(hot & (col == 7), buf | jnp.asarray(or_flags, I16), buf)
    if v1 is not None:
        buf = jnp.where(hot & (col == 5), jnp.asarray(v1, I16), buf)
    if target is not None:
        flushed = idx < ev.fin                     # an already-aliased record takes the alias now; else flush does it
        tgt = jnp.where(flushed, alias(st, target), jnp.asarray(target, I32))
        buf = jnp.where(hot & (col == 3), tgt.astype(I16), buf)
    return st.replace(events=ev.replace(buf=buf))


def new_this_step(st: S.State):
    """(records [NE, 8] oldest first, valid [NE]) written since the current step began (overflow keeps the last NE)."""
    ev = st.events
    n = jnp.minimum(ev.count - ev.step_start, S.NE)
    j = jnp.arange(S.NE)
    absolute = ev.count - n + j
    return ev.buf[absolute % S.NE], j < n


def last_k(st: S.State, k: int):
    """The last k records, oldest first, zero-padded at the front when fewer exist."""
    ev = st.events
    j = jnp.arange(k)
    absolute = ev.count - k + j
    ok = absolute >= 0
    return jnp.where(ok[:, None], ev.buf[jnp.maximum(absolute, 0) % S.NE], 0)
