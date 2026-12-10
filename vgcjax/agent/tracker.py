"""Belief glue for RL rollouts: fold one engine decision's public information into the Bo1 opponent belief.

    b = belief_step(b, pri, state_before, state_after, EV.new_this_step(state_after), player, cfg, dex)

`state_before` is the state the actions were chosen at, `state_after` the next decision state (phase != CONT; a CONT
state_after is a no-op, so with continuation micro-steps keep the decision state as state_before). Pure, jit- and
vmap-able (player may be traced), integer engine maths, static bounds. Needs EngineConfig.closed_sheets (the reveal
filter lives in battle/revealed.py and is shared with the Bo1 observation) and events=True.

What is read, from `player`'s point of view (o = the opponent):
  reveals   the change of State.events.rev between the two states for side o: a new sheet item -> reveal_item, ability
            -> reveal_ability, move -> reveal_move. That covers ITEM / ENDITEM / ACTIVATE 'item:' / Frisk / Mega stone,
            ABILITY / ACTIVATE 'ability:' / BLOCK / '-immune [from] ability' and MOVE lines, with revealed.py's taint
            and called-move filters (at most 6 reveals per sheet slot per step: never overflows).
  damage    one direct hit (DAMAGE with no [from]) of a MOVE line, with only CRIT / SUPEREFFECTIVE / RESISTED / MISS /
            IMMUNE / other direct DAMAGE lines between the MOVE and the DAMAGE (a Focus Sash, Sturdy, Disguise,
            Endure, resist berry or protection line in between drops it), a single hit on that target (multi-hit and
            Parental Bond dropped), a move the calculator models (base power > 0, no fixed damage / OHKO: a
            basePowerCallback move with base power 0 such as Low Kick is skipped), and no board-changing record
            earlier in the step (switch, boost, weather /
            terrain / field / side condition, item / ability line, status, volatile start / end, Mega, forme change,
            Transform, Helping Hand ...), so the board at the hit is state_before up to HP:
    taken   opponent MOVE -> our mon: damage_taken with our exact HP loss (state_before - state_after), only if that
            hit is our mon's only HP change in the step and it survived (a KO only bounds the damage). '-crit' and
            '[spread]' are passed through.
    dealt   our MOVE -> opponent mon: damage_dealt with the public HP% before (tracked through the step's DAMAGE /
            HEAL / SETHP / SWITCH lines from state_before's public %) and after (the DAMAGE line); our attacker must
            have had no HP change earlier in the step (pinch abilities / HP-based power).
  speed     an opponent and one of our MOVE lines of the step, both moves damaging, same base priority, not Flying
            type (Gale Wings), no drain (Triage), not Grassy Glide, not a called move, no board-changing record before
            the later one -> speed_order (ties allowed both ways). Skipped for the whole step when Trick Room is up
            at state_before, a Quick Claw / Quick Draw activation, an After You / Quash / Instruct line, or when either
            mon's species can have Quick Draw / Stall (ours: its actual ability).
Capacities are static (n_taken, n_dealt, n_speed keyword arguments); an observation beyond them, or PublicEvents
lost to the ring before state_after (more than NE records in the decision), sets Belief.overflow (and lost records
skip every damage / speed update of the step: a board change might be among them).

No hidden opponent information enters the likelihoods: the hypothetical boards start from public_board(state_before),
which replaces every hidden field of the opponent's brought mons and sheet (item, ability, nature, SP, stats, HP, moves,
PP, item state) by the belief's MAP skeleton / SP modes, the revealed values and the public HP%; belief.py then puts
the hypothesis on the mon being inferred. Remaining approximations (documented, not leaks of the true set): the
opponent's ability_state / volatile states are the real ones (their visible effects are public), and which unrevealed
mons were brought is not used by damage.
Not handled: Illusion (lines name the disguise, so a Zoroark's moves are attributed to the disguise), Trace copying a
legal ability, moves the calculator does not model (fixed damage etc. give a flat likelihood: harmless).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from vgcjax.agent import belief as BL
from vgcjax.battle import common as C
from vgcjax.battle import events as EV
from vgcjax.battle import revealed as RV
from vgcjax.battle import state as S
from vgcjax.battle.util import mget, mset
from vgcjax.core import stats as ST
from vgcjax.data import ids

I32 = jnp.int32
NE = S.NE

# records between a MOVE and one of its DAMAGE lines that keep the hit clean
_CLEAN = (EV.EV_MOVE, EV.EV_CRIT, EV.EV_SUPER, EV.EV_RESIST, EV.EV_MISS, EV.EV_IMMUNE)
# records that change the board (stats / speed / damage modifiers) for the rest of the step
_DIRTY = (EV.EV_SWITCH, EV.EV_BOOST, EV.EV_SETBOOST, EV.EV_CLEARALLBOOST, EV.EV_CLEARNEGATIVEBOOST, EV.EV_CLEARBOOST,
          EV.EV_COPYBOOST, EV.EV_WEATHER, EV.EV_FIELDSTART, EV.EV_FIELDEND, EV.EV_SIDESTART, EV.EV_SIDEEND, EV.EV_ITEM,
          EV.EV_ENDITEM, EV.EV_ABILITY, EV.EV_STATUS, EV.EV_CURESTATUS, EV.EV_START, EV.EV_END, EV.EV_MEGA,
          EV.EV_DETAILSCHANGE, EV.EV_FORMECHANGE, EV.EV_TRANSFORM, EV.EV_SWAP, EV.EV_REPLACE, EV.EV_SETHP, EV.EV_TURN)


def _in(x, vals):
    vals = [v for v in vals if v != RV.NEVER]
    if not vals:
        return jnp.zeros((), bool)
    return jnp.any(jnp.asarray(x, I32) == jnp.asarray(vals, I32))


def _can_have(dex, species, names):
    sa = dex.species_abilities[species].astype(I32)
    vals = [ids.ABILITIES.index(n) for n in names if n in ids.ABILITIES]
    if not vals:
        return jnp.zeros((), bool)
    return jnp.any(sa[:, None] == jnp.asarray(vals, I32)[None, :])


def _hp_from_pct(pct, maxhp):
    """The smallest HP showing `pct` (PS Champions getHealth), 1 if alive."""
    pct, maxhp = jnp.asarray(pct, I32), jnp.asarray(maxhp, I32)
    return jnp.where(pct > 0, jnp.maximum((pct * maxhp + 99) // 100, 1), 0)


def _set(arr, ref, v, on=True):
    return mset(arr, ref, jnp.asarray(v).astype(arr.dtype), on)


def public_board(st: S.State, b: BL.Belief, pri: BL.Priors, dex, player) -> S.State:
    """`st` with every hidden field of the opponent's brought mons and team sheet replaced: MAP skeleton (revealed
    item / ability win over it) and SP modes, the public HP% (as the smallest consistent HP), item 0 after a public
    item loss, a forme's own ability after a Mega / forme change."""
    o = 1 - jnp.asarray(player, I32)
    rv = RV.revealed(st)
    kmap = jnp.argmax(b.logw, axis=-1).astype(I32)                     # [6]
    modes = jnp.argmax(b.sp, axis=-1).astype(I32)                       # [6, 6]
    sp_ = b.species
    s_item = jnp.where(rv.item[o] > 0, rv.item[o].astype(I32), pri.skel_item[sp_, kmap].astype(I32))
    s_ab = jnp.where(rv.ability[o] > 0, rv.ability[o].astype(I32), pri.skel_ability[sp_, kmap].astype(I32))
    s_nat = pri.skel_nature[sp_, kmap].astype(I32)
    s_mv = pri.skel_moves[sp_, kmap].astype(I32)                        # [6, 4]
    tm = st.team
    tm = tm.replace(item=tm.item.at[o].set(s_item.astype(tm.item.dtype)),
                    ability=tm.ability.at[o].set(s_ab.astype(tm.ability.dtype)),
                    nature=tm.nature.at[o].set(s_nat.astype(tm.nature.dtype)),
                    moves=tm.moves.at[o].set(s_mv.astype(tm.moves.dtype)),
                    sp=tm.sp.at[o].set(modes.astype(tm.sp.dtype)))
    m = st.mons
    for bb in range(4):
        ref = o * 4 + bb
        sh_raw = st.sides.brought_sheet_idx[o, bb].astype(I32)
        ok = sh_raw >= 0
        sh = jnp.maximum(sh_raw, 0)
        cur = mget(m.species, ref).astype(I32)
        forme = cur != sp_[sh]
        gone = (rv.taint[o, sh].astype(I32) & RV.T_GONE) != 0
        item = jnp.where(gone, 0, s_item[sh])
        ab = jnp.where(forme, dex.species_abilities[cur, 0].astype(I32), s_ab[sh])
        maxhp, stats = ST.calc_stats(dex.species_base_stats[cur], modes[sh], dex.nature_plus[s_nat[sh]],
                                     dex.nature_minus[s_nat[sh]])
        pct, _ = EV.hp_public(mget(m.hp, ref), mget(m.maxhp, ref))
        mv = s_mv[sh]
        m = m.replace(item=_set(m.item, ref, item, ok), last_item=_set(m.last_item, ref, 0, ok),
                      ability=_set(m.ability, ref, ab, ok), base_ability=_set(m.base_ability, ref, s_ab[sh], ok),
                      ability_state_of=_set(m.ability_state_of, ref, ab, ok),
                      item_state=_set(m.item_state, ref, jnp.zeros(m.item_state.shape[2:], I32), ok),
                      nature=_set(m.nature, ref, s_nat[sh], ok), sp=_set(m.sp, ref, modes[sh], ok),
                      stats=_set(m.stats, ref, stats, ok), maxhp=_set(m.maxhp, ref, maxhp, ok),
                      hp=_set(m.hp, ref, _hp_from_pct(pct, maxhp), ok), move_ids=_set(m.move_ids, ref, mv, ok),
                      pp=_set(m.pp, ref, jnp.where(mv > 0, dex.move_pp[mv], 0), ok),
                      maxpp=_set(m.maxpp, ref, jnp.where(mv > 0, dex.move_pp[mv], 0), ok))
    return st.replace(team=tm, mons=m)


def _with_pct(st: S.State, ref, pct):
    m = st.mons
    hp = _hp_from_pct(pct, mget(m.maxhp, ref))
    return st.replace(mons=m.replace(hp=_set(m.hp, ref, hp)))


def scan_events(st0: S.State, recs, valid, player, dex, n_taken=2, n_dealt=1, n_movers=4):
    """One pass over the decision's records -> fixed-size observation buffers (see module docstring)."""
    p = jnp.asarray(player, I32)
    o = 1 - p
    m0 = st0.mons
    pct0 = jnp.stack([EV.hp_public(m0.hp.reshape(-1)[r], m0.maxhp.reshape(-1)[r])[0] for r in range(8)])
    z = lambda n: jnp.zeros(n, I32)  # noqa: E731
    car = dict(dirty=jnp.zeros((), bool), dirty_at=jnp.zeros((), bool), clean=jnp.zeros((), bool),
               u=jnp.asarray(-1, I32), move=jnp.asarray(0, I32), mflags=jnp.asarray(0, I32), seq=jnp.asarray(0, I32),
               u_pct=jnp.asarray(0, I32),
               crit=jnp.zeros(8, bool), hit=jnp.zeros(8, bool), pct=pct0.astype(I32), hpchg=z(8),
               prev_u=jnp.asarray(-1, I32), speed_bad=jnp.zeros((), bool), over=jnp.zeros((), bool),
               # taken: valid, opp, ours, move, crit, spread, seq, att_pct
               tk=jnp.zeros((n_taken, 8), I32), ntk=jnp.asarray(0, I32),
               # dealt: valid, opp, ours, move, crit, spread, seq, pct_before, pct_after
               dl=jnp.zeros((n_dealt, 9), I32), ndl=jnp.asarray(0, I32),
               # movers: valid, ref, idx, priority, eligible
               mvr=jnp.zeros((n_movers, 5), I32), nmv=jnp.asarray(0, I32))
    qc, qd = RV.ieff("quickclaw"), RV.aeff("quickdraw")
    order_moves = [RV.mid(n) for n in ("afteryou", "quash", "instruct")]
    ggl = RV.mid("grassyglide")
    flying = ids.TYPE_FLYING

    def push(buf, n, row, on):
        put = on & (n < buf.shape[0])
        buf = jnp.where(((jnp.arange(buf.shape[0]) == n) & put)[:, None], row[None, :], buf)
        return buf, n + put.astype(I32), on & ~put

    def body(c, x):
        rec, ok = x
        rec = rec.astype(I32)
        kind, a, t, mv, v1, fl = rec[1], rec[2], rec[3], rec[4], rec[5], rec[7]
        ac = jnp.clip(a, 0, 7)
        a_side = ac // 4
        n = dict(c)
        is_move = ok & (kind == EV.EV_MOVE)
        # ---- MOVE: a new attack context; speed eligibility
        called = is_move & (c["prev_u"] == a)
        n["prev_u"] = jnp.where(is_move, a, jnp.where(ok & (kind == EV.EV_TURN), -1, c["prev_u"]))
        n["seq"] = c["seq"] + is_move.astype(I32)
        n["u"] = jnp.where(is_move, a, c["u"])
        n["move"] = jnp.where(is_move, mv, c["move"])
        n["mflags"] = jnp.where(is_move, fl, c["mflags"])
        n["dirty_at"] = jnp.where(is_move, c["dirty"], c["dirty_at"])
        n["u_pct"] = jnp.where(is_move, c["pct"][ac], c["u_pct"])
        n["crit"] = jnp.where(is_move, False, c["crit"])
        n["hit"] = jnp.where(is_move, False, c["hit"])
        mvc = jnp.clip(mv, 0, dex.move_category.shape[0] - 1)
        dmg_move = (dex.move_category[mvc] != ids.CAT_STATUS) & (dex.move_drain[mvc, 0] == 0) & (mv != ggl) & \
            (dex.move_type[mvc] != flying)
        sp_a = mget(m0.species, ac).astype(I32)
        risky = jnp.where(a_side == o, _can_have(dex, sp_a, ("quickdraw", "stall")),
                          _in(mget(m0.ability, ac), [ids.ABILITIES.index(x) for x in ("quickdraw", "stall")
                                                    if x in ids.ABILITIES]))
        elig = dmg_move & ~called & ~c["dirty"] & ~risky
        row = jnp.stack([jnp.asarray(1, I32), a, n["seq"], dex.move_priority[mvc].astype(I32), elig.astype(I32)])
        n["mvr"], n["nmv"], _ = push(c["mvr"], c["nmv"], row, is_move & (a >= 0))
        n["speed_bad"] = c["speed_bad"] | (ok & (kind == EV.EV_ACTIVATE) & ((mv == qc) | (mv == qd))) | \
            (is_move & _in(mv, order_moves))
        # ---- clean-hit bookkeeping
        hitline = ok & (kind == EV.EV_DAMAGE) & (fl == 0)
        allowed = _in(kind, _CLEAN) | hitline
        n["clean"] = jnp.where(is_move, True, c["clean"] & (allowed | ~ok))
        n["crit"] = n["crit"] | ((jnp.arange(8) == ac) & ok & (kind == EV.EV_CRIT))
        # a direct hit
        uc = jnp.clip(c["u"], 0, 7)
        cm = jnp.clip(c["move"], 0, dex.move_bp.shape[0] - 1)
        calc_ok = (dex.move_bp[cm] > 0) & (dex.move_fixed_damage[cm] == 0) & (dex.move_ohko[cm] == 0)   # modelled
        live = hitline & (c["u"] >= 0) & c["clean"] & ~c["dirty_at"] & calc_ok
        dup = live & c["hit"][ac]
        # multi-hit / Parental Bond: drop what this move already buffered for this target
        tk_kill = dup & (c["tk"][:, 6] == c["seq"]) & (c["tk"][:, 2] == a)
        dl_kill = dup & (c["dl"][:, 6] == c["seq"]) & (c["dl"][:, 1] == a)
        tk = c["tk"].at[:, 0].set(jnp.where(tk_kill, 0, c["tk"][:, 0]))
        dl = c["dl"].at[:, 0].set(jnp.where(dl_kill, 0, c["dl"][:, 0]))
        first = live & ~c["hit"][ac]
        n["hit"] = n["hit"] | ((jnp.arange(8) == ac) & hitline)
        spread = ((c["mflags"] & EV.F_SPREAD) != 0).astype(I32)
        crit = c["crit"][ac].astype(I32)
        u_side = uc // 4
        taken = first & (u_side == o) & (a_side == p)
        dealt = first & (u_side == p) & (a_side == o) & (c["hpchg"][uc] == 0)
        tk, n["ntk"], drop1 = push(tk, c["ntk"], jnp.stack([jnp.asarray(1, I32), uc, a, c["move"], crit, spread,
                                                           c["seq"], c["u_pct"]]), taken)
        dl, n["ndl"], drop2 = push(dl, c["ndl"], jnp.stack([jnp.asarray(1, I32), a, uc, c["move"], crit, spread,
                                                           c["seq"], c["pct"][ac], v1]), dealt)
        n["tk"], n["dl"] = tk, dl
        # ---- HP and board state
        hpline = ok & ((kind == EV.EV_DAMAGE) | (kind == EV.EV_HEAL) | (kind == EV.EV_SETHP))
        n["hpchg"] = c["hpchg"] + ((jnp.arange(8) == ac) & hpline).astype(I32)
        n["pct"] = jnp.where((jnp.arange(8) == ac) & (hpline | (ok & (kind == EV.EV_SWITCH))), v1, c["pct"])
        dirty = ok & (_in(kind, _DIRTY) | ((kind == EV.EV_SINGLETURN) & (mv == ids.MOVE_BASE + RV.mid("helpinghand") - 1)))
        n["dirty"] = c["dirty"] | dirty
        n["over"] = c["over"] | drop1 | drop2
        return n, None

    car, _ = lax.scan(body, car, (recs, valid))
    return car


def _apply_reveals(b: BL.Belief, pri, rv0, rv1, o):
    for i in range(6):
        new_item = (rv1.item[o, i] > 0) & (rv0.item[o, i] == 0)
        b = jax.tree_util.tree_map(lambda x, y: jnp.where(new_item, x, y),
                                   BL.reveal_item(b, pri, i, rv1.item[o, i].astype(I32)), b)
        new_ab = (rv1.ability[o, i] > 0) & (rv0.ability[o, i] == 0)
        b = jax.tree_util.tree_map(lambda x, y: jnp.where(new_ab, x, y),
                                   BL.reveal_ability(b, pri, i, rv1.ability[o, i].astype(I32)), b)
        for j in range(4):
            new_mv = (rv1.moves[o, i, j] > 0) & (rv0.moves[o, i, j] == 0)
            b = jax.tree_util.tree_map(lambda x, y: jnp.where(new_mv, x, y),
                                       BL.reveal_move(b, pri, i, rv1.moves[o, i, j].astype(I32)), b)
    return b


def _slot_info(st0, rv0, b, ref, dex):
    """(sheet slot, item_ovr, ability_ovr, usable) of opponent battle ref for the hypothesis boards."""
    r = jnp.clip(ref, 0, 7)
    side = r // 4
    sh = jnp.maximum(st0.sides.brought_sheet_idx[side, r % 4].astype(I32), 0)
    taint = rv0.taint[side, sh].astype(I32)
    cur = mget(st0.mons.species, r).astype(I32)
    forme = cur != b.species[sh]
    item_ovr = jnp.where((taint & RV.T_GONE) != 0, 0, -1)
    ab_ovr = jnp.where(forme, dex.species_abilities[cur, 0].astype(I32), -1)
    usable = ((taint & RV.T_ITEM) == 0) & (((taint & RV.T_ABILITY) == 0) | forme)
    return sh, item_ovr, ab_ovr, usable


def belief_step(b: BL.Belief, pri: BL.Priors, st0: S.State, st1: S.State, events, player, cfg, dex,
                n_taken=2, n_dealt=1, n_speed=2, fast=False, fallback=True) -> BL.Belief:
    """Fold one decision's public information (see module docstring). events = EV.new_this_step(st1).
    fast: damage likelihoods via fastcalc (belief.damage_*_fast); fallback=False additionally skips the exact slow
    rows for HP-reading effects (RL rollouts under vmap, where every fallback branch would otherwise run)."""
    taken_fn = (lambda *a, **k: BL.damage_taken_fast(*a, fallback=fallback, **k)) if fast else BL.damage_taken
    dealt_fn = (lambda *a, **k: BL.damage_dealt_fast(*a, fallback=fallback, **k)) if fast else BL.damage_dealt
    if not cfg.closed_sheets:
        raise ValueError("belief_step reads State.events.rev: needs EngineConfig(closed_sheets=True)")
    recs, valid = events
    p = jnp.asarray(player, I32)
    o = 1 - p
    b_in = b
    rv0, rv1 = RV.revealed(st0), RV.revealed(st1)
    b = _apply_reveals(b, pri, rv0, rv1, o)
    lost = (st1.events.count - st1.events.step_start) > NE
    c = scan_events(st0, recs, valid, p, dex, n_taken=max(n_taken, 1), n_dealt=max(n_dealt, 1))
    board = public_board(st0, b, pri, dex, p)
    over = c["over"] | lost
    m0, m1 = st0.mons, st1.mons

    def taken_body(i, b):
        row = c["tk"][i]
        _, opp, ours, move, crit, spread, _, att_pct = [row[j] for j in range(8)]
        hp0, hp1 = mget(m0.hp, ours).astype(I32), mget(m1.hp, ours).astype(I32)
        observed = hp0 - hp1
        sh, iov, aov, usable = _slot_info(st0, rv0, b, opp, dex)
        ok = (row[0] == 1) & ~lost & (c["hpchg"][jnp.clip(ours, 0, 7)] == 1) & (hp1 > 0) & (observed > 0) & usable & \
            (mget(m0.maxhp, ours) == mget(m1.maxhp, ours))
        h = _with_pct(board, opp, att_pct)
        return lax.cond(ok, lambda b: taken_fn(b, pri, h, dex, cfg, sh, opp, ours, move, crit == 1, observed,
                                                      spread=spread == 1, item_ovr=iov, ability_ovr=aov),
                        lambda b: b, b)

    def dealt_body(i, b):
        row = c["dl"][i]
        _, opp, ours, move, crit, spread, _, pb, pa = [row[j] for j in range(9)]
        sh, iov, aov, usable = _slot_info(st0, rv0, b, opp, dex)
        ok = (row[0] == 1) & ~lost & usable & (pb > 0)
        h = _with_pct(board, opp, pb)
        return lax.cond(ok, lambda b: dealt_fn(b, pri, h, dex, cfg, sh, opp, ours, move, crit == 1, pb, pa,
                                                      spread=spread == 1, item_ovr=iov, ability_ovr=aov),
                        lambda b: b, b)

    if n_taken > 0:
        b = lax.fori_loop(0, n_taken, taken_body, b)
    if n_dealt > 0:
        b = lax.fori_loop(0, n_dealt, dealt_body, b)
    # speed pairs (ours x theirs) among the eligible movers, in record order
    mvr = c["mvr"]
    nm = mvr.shape[0]
    side = jnp.clip(mvr[:, 1], 0, 7) // 4
    el = (mvr[:, 0] == 1) & (mvr[:, 4] == 1)
    pairs = [(i, j) for i in range(nm) for j in range(nm) if i != j]
    pv = jnp.stack([el[i] & el[j] & (side[i] == o) & (side[j] == p) & (mvr[i, 3] == mvr[j, 3]) for i, j in pairs])
    pv = pv & ~c["speed_bad"] & ~C.trick_room(st0) & ~lost
    rank = jnp.cumsum(pv.astype(I32)) - 1
    over = over | (jnp.sum(pv.astype(I32)) > n_speed)
    pi = jnp.asarray([i for i, _ in pairs], I32)
    pj = jnp.asarray([j for _, j in pairs], I32)

    def speed_body(q, b):
        sel = pv & (rank == q)
        any_ = jnp.any(sel)
        k = jnp.argmax(sel)
        i, j = pi[k], pj[k]
        opp, ours = mvr[i, 1], mvr[j, 1]
        sh, iov, aov, usable = _slot_info(st0, rv0, b, opp, dex)
        opp_first = mvr[i, 2] < mvr[j, 2]
        return lax.cond(any_ & usable, lambda b: BL.speed_order(b, pri, board, dex, sh, opp, ours, opp_first,
                                                               item_ovr=iov, ability_ovr=aov),
                        lambda b: b, b)

    if n_speed > 0:
        b = lax.fori_loop(0, n_speed, speed_body, b)
    b = b.replace(overflow=b.overflow | over)
    cont = st1.meta.phase == S.CONT
    return jax.tree_util.tree_map(lambda x, y: jnp.where(cont, y, x), b, b_in)


# ------------------------------------------------------------------ batched (pooled) belief update for RL rollouts
# belief_step's static per-decision budgets make every battle of a vmapped batch pay for its capacity on every env step
# (a lax.cond under vmap runs its branch), so RL kept them at 1 and dropped the rest of a turn's evidence. All of a
# decision's observations are judged on the same state_before board, so their likelihood grids are independent: the
# batch-level update below lists every usable observation of every (battle, player) (per-decision capacities sized to
# what a doubles turn can produce), packs them into shared pools sized to the batch average, computes all grids in one
# vmap, and folds them back per belief in belief_step's order (taken, dealt, speed). Differences from belief_step,
# documented: the grids use the belief modes of state_before (belief_step re-reads them after each fold), and an
# observation is dropped (Belief.overflow) only when a per-decision capacity or the batch pool is exceeded.

def observation_rows(b: BL.Belief, pri: BL.Priors, st0: S.State, st1: S.State, events, player, dex, n_taken=4,
                     n_dealt=4, n_speed=4):
    """One (battle, player) decision: (belief after the reveals, observation rows, dropped flag).
    rows: tk i32[n_taken, 11] (ok, opp, ours, move, crit, spread, att_pct, observed, slot, item_ovr, ability_ovr),
          dl i32[n_dealt, 11] (ok, opp, ours, move, crit, spread, pct_before, pct_after, slot, item_ovr, ability_ovr),
          sp i32[n_speed, 7]  (ok, opp, ours, opp_first, slot, item_ovr, ability_ovr).
    The usability tests are belief_step's (taken_body / dealt_body / speed pairs)."""
    recs, valid = events
    p = jnp.asarray(player, I32)
    o = 1 - p
    rv0, rv1 = RV.revealed(st0), RV.revealed(st1)
    b = _apply_reveals(b, pri, rv0, rv1, o)
    lost = (st1.events.count - st1.events.step_start) > NE
    c = scan_events(st0, recs, valid, p, dex, n_taken=n_taken, n_dealt=n_dealt)
    m0, m1 = st0.mons, st1.mons

    def tk_row(row):
        _, opp, ours, move, crit, spread, _, att_pct = [row[j] for j in range(8)]
        hp0, hp1 = mget(m0.hp, ours).astype(I32), mget(m1.hp, ours).astype(I32)
        observed = hp0 - hp1
        sh, iov, aov, usable = _slot_info(st0, rv0, b, opp, dex)
        ok = (row[0] == 1) & ~lost & (c["hpchg"][jnp.clip(ours, 0, 7)] == 1) & (hp1 > 0) & (observed > 0) & usable & \
            (mget(m0.maxhp, ours) == mget(m1.maxhp, ours))
        return jnp.stack([ok.astype(I32), opp, ours, move, crit, spread, att_pct, observed, sh, iov, aov]).astype(I32)

    def dl_row(row):
        _, opp, ours, move, crit, spread, _, pb, pa = [row[j] for j in range(9)]
        sh, iov, aov, usable = _slot_info(st0, rv0, b, opp, dex)
        ok = (row[0] == 1) & ~lost & usable & (pb > 0)
        return jnp.stack([ok.astype(I32), opp, ours, move, crit, spread, pb, pa, sh, iov, aov]).astype(I32)

    tk = jax.vmap(tk_row)(c["tk"])
    dl = jax.vmap(dl_row)(c["dl"])
    mvr = c["mvr"]
    nm = mvr.shape[0]
    side = jnp.clip(mvr[:, 1], 0, 7) // 4
    el = (mvr[:, 0] == 1) & (mvr[:, 4] == 1)
    pairs = [(i, j) for i in range(nm) for j in range(nm) if i != j]
    pv = jnp.stack([el[i] & el[j] & (side[i] == o) & (side[j] == p) & (mvr[i, 3] == mvr[j, 3]) for i, j in pairs])
    pv = pv & ~c["speed_bad"] & ~C.trick_room(st0) & ~lost
    rank = jnp.cumsum(pv.astype(I32)) - 1
    pi = jnp.asarray([i for i, _ in pairs], I32)
    pj = jnp.asarray([j for _, j in pairs], I32)

    def sp_row(q):
        sel = pv & (rank == q)
        k = jnp.argmax(sel)
        opp, ours = mvr[pi[k], 1], mvr[pj[k], 1]
        sh, iov, aov, usable = _slot_info(st0, rv0, b, opp, dex)
        ok = jnp.any(sel) & usable
        return jnp.stack([ok.astype(I32), opp, ours, (mvr[pi[k], 2] < mvr[pj[k], 2]).astype(I32), sh, iov,
                          aov]).astype(I32)

    sp = jax.vmap(sp_row)(jnp.arange(n_speed))
    dropped = c["over"] | lost | (jnp.sum(pv.astype(I32)) > n_speed)
    return b, dict(tk=tk, dl=dl, sp=sp), dropped


def _pool(ok, cap):
    """ok bool[N] -> (src i32[cap]: row index of pool entry q (N = empty), pos i32[N]: pool entry of row n or -1)."""
    n = ok.shape[0]
    rank = jnp.cumsum(ok.astype(I32)) - 1
    keep = ok & (rank < cap)
    src = jnp.full(cap, n, I32).at[jnp.where(keep, rank, cap)].set(jnp.arange(n, dtype=I32), mode="drop")
    return src, jnp.where(keep, rank, -1)


def pooled_update(bel: BL.Belief, pri: BL.Priors, st0: S.State, st1: S.State, events, cfg, dex, n_taken=4, n_dealt=4,
                  n_speed=4, pool_taken=1.0, pool_dealt=1.0, pool_speed=1.0):
    """Batch-level belief update after one engine step: bel stacked [B, 2] (player p's belief about side 1 - p), st0
    the decision states the actions were chosen at [B], st1 the states after the step [B], events
    EV.new_this_step(st1) batched. A (battle, player) whose st1 is a CONT micro-step keeps its belief unchanged
    (belief_step's contract). pool_*: shared pool sizes as a multiple of the number of beliefs (B x 2); an observation
    beyond its pool is dropped and raises that belief's overflow flag."""
    B = st0.meta.phase.shape[0]
    players = jnp.arange(2)
    b_rev, rows, dropped = jax.vmap(lambda b2, s0, s1, ev: jax.vmap(
        lambda b, p: observation_rows(b, pri, s0, s1, ev, p, dex, n_taken, n_dealt, n_speed))(b2, players))(
        bel, st0, st1, events)
    decided = st1.meta.phase != S.CONT                                              # [B]
    live = lambda r: (r[..., 0] == 1) & decided[:, None, None]                      # noqa: E731
    tmapj = jax.tree_util.tree_map

    def grids(kind, cap, lik_fn, shape):
        r = rows[kind]                                                              # [B, 2, n, F]
        n = r.shape[2]
        ok = live(r).reshape(-1)
        src, pos = _pool(ok, cap)
        e, pl, j = src // (2 * n), (src // n) % 2, src % n
        valid = src < ok.shape[0]
        e, pl = jnp.where(valid, e, 0), jnp.where(valid, pl, 0)

        def one(e, pl, j, v):
            s0 = tmapj(lambda x: x[e], st0)
            b = tmapj(lambda x: x[e, pl], b_rev)
            row = r[e, pl, j]
            L = lik_fn(b, s0, pl, row)
            return jnp.where(v, L, 1.0)
        L = jax.vmap(one)(e, pl, j, valid) if cap > 0 else jnp.ones((0,) + shape)
        return L, pos.reshape(B, 2, n), ok.reshape(B, 2, n) & (pos.reshape(B, 2, n) < 0)

    def taken_lik(b, s0, pl, row):
        _, opp, ours, move, crit, spread, att_pct, observed, sh, iov, aov = [row[i] for i in range(11)]
        h = _with_pct(public_board(s0, b, pri, dex, pl), opp, att_pct)
        return BL.damage_taken_lik_fast(b, pri, h, dex, cfg, sh, opp, ours, move, crit == 1, observed,
                                        spread=spread == 1, item_ovr=iov, ability_ovr=aov, fallback=False)

    def dealt_lik(b, s0, pl, row):
        _, opp, ours, move, crit, spread, pb, pa, sh, iov, aov = [row[i] for i in range(11)]
        h = _with_pct(public_board(s0, b, pri, dex, pl), opp, pb)
        return BL.damage_dealt_lik_fast(b, pri, h, dex, cfg, sh, opp, ours, move, crit == 1, pb, pa,
                                        spread=spread == 1, item_ovr=iov, ability_ovr=aov, fallback=False)

    def speed_lik(b, s0, pl, row):
        _, opp, ours, opp_first, sh, iov, aov = [row[i] for i in range(7)]
        return BL.speed_lik(b, pri, public_board(s0, b, pri, dex, pl), dex, sh, opp, ours, opp_first == 1,
                            item_ovr=iov, ability_ovr=aov)

    K = pri.skel_w.shape[1]
    nb = 2 * B
    cap = lambda f: int(round(f * nb))                                              # noqa: E731
    Lt, pos_t, drop_t = grids("tk", cap(pool_taken), taken_lik, (K, BL.NSP))
    Ld, pos_d, drop_d = grids("dl", cap(pool_dealt), dealt_lik, (K, BL.NSP, BL.NSP))
    Ls, pos_s, drop_s = grids("sp", cap(pool_speed), speed_lik, (K, BL.NSP))

    def fold(b, rt, rd, rs, pt, pd, ps):
        for j in range(rt.shape[0]):
            row, q = rt[j], pt[j]
            Lq = Lt[jnp.maximum(q, 0)] if Lt.shape[0] else jnp.ones((K, BL.NSP))
            nb_ = BL._apply_joint(b, row[8], Lq, BL.off_stat(dex, row[3]))
            b = tmapj(lambda x, y: jnp.where(q >= 0, x, y), nb_, b)
        for j in range(rd.shape[0]):
            row, q = rd[j], pd[j]
            Lq = Ld[jnp.maximum(q, 0)] if Ld.shape[0] else jnp.ones((K, BL.NSP, BL.NSP))
            nb_ = BL._apply_joint(b, row[8], None, BL.HP, Lq, BL.def_stat(dex, row[3]))
            b = tmapj(lambda x, y: jnp.where(q >= 0, x, y), nb_, b)
        for j in range(rs.shape[0]):
            row, q = rs[j], ps[j]
            Lq = Ls[jnp.maximum(q, 0)] if Ls.shape[0] else jnp.ones((K, BL.NSP))
            nb_ = BL._apply_joint(b, row[4], Lq, BL.SPE)
            b = tmapj(lambda x, y: jnp.where(q >= 0, x, y), nb_, b)
        return b

    b_new = jax.vmap(jax.vmap(fold))(b_rev, rows["tk"], rows["dl"], rows["sp"], pos_t, pos_d, pos_s)
    over = dropped | drop_t.any(-1) | drop_d.any(-1) | drop_s.any(-1)               # [B, 2]
    b_new = b_new.replace(overflow=b_new.overflow | over)
    keep = ~decided[:, None]
    return tmapj(lambda x, y: jnp.where(keep.reshape(keep.shape + (1,) * (x.ndim - 2)), y, x), b_new, bel)
