"""Agent tools over the exact calculator and the Bo1 belief (pure JAX, jit / vmap-able; static args are Python values).

  damage_calc(..., direction="out" | "in")  [min %, median %, max %, P(KO)] of one move, marginalised over the
                                            belief: skeleton probabilities x the SP marginals of the stats the damage
                                            reads x the 16 rolls (uniform), optionally mixed with a crit
  opp_threats(...)                          the same for every move of every skeleton of the opponent mon into ours
  speed_sieve(...)                          P(the opponent mon acts first in a shared priority bracket) and P(tie)
                                            on the current field and with Trick Room / either Tailwind forced on
  stat_prior(pri, species), stat_posterior(b, pri, slot)
                                            skeleton probabilities and item / ability / move / nature marginals

Damage comes from belief.dealt_damage_grid / taken_damage_grid (vgcjax/agent/fastcalc.py: engine-exact, one event
chain per skeleton). Percentages are of the target's max HP (hypothesised for the opponent); KO means damage >= its
current HP (the opponent's: the board's HP fraction applied to the hypothesised max HP, as belief._hyp_state does).
min / max: tail=0 gives the support of the joint weight (note the belief's SP factors carry an epsilon floor after
an update, so every spread is in the support then); tail=q gives the q / 1-q weighted quantiles.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from vgcjax.agent import belief as BL
from vgcjax.battle import common as C
from vgcjax.battle.util import mget
from vgcjax.data import ids
from vgcjax.effects import conditions as CO

F32, I32 = jnp.float32, jnp.int32
NSP = BL.NSP


def _wstats(vals, w, ko, tail=0.0):
    """f32[4] (min, median, max, P(KO)) of the discrete distribution vals (any shape) with weights w (same shape,
    unnormalised) and KO indicator ko. NaNs when the total weight is 0."""
    v = vals.reshape(-1).astype(F32)
    w = w.reshape(-1).astype(F32)
    tot = jnp.sum(w)
    wn = w / jnp.maximum(tot, 1e-30)
    o = jnp.argsort(v)
    vs, ws = v[o], wn[o]
    c = jnp.cumsum(ws)
    med = vs[jnp.argmax(c >= 0.5)]
    if tail > 0:
        mn = vs[jnp.argmax(c > tail)]
        mx = vs[v.shape[0] - 1 - jnp.argmax(((c - ws) < 1.0 - tail)[::-1])]
    else:
        pos = wn > 0
        mn = jnp.min(jnp.where(pos, v, jnp.inf))
        mx = jnp.max(jnp.where(pos, v, -jnp.inf))
    pko = jnp.sum(wn * ko.reshape(-1).astype(F32))
    out = jnp.stack([mn, med, mx, pko])
    return jnp.where(tot > 0, out, jnp.nan)


def _opp_hp_now(st, opp_ref, mx):
    """The opponent's current HP for hypothesised max HP mx (the board's HP fraction, belief._hyp_state's rule)."""
    num = mget(st.mons.hp, opp_ref).astype(I32)
    den = jnp.maximum(mget(st.mons.maxhp, opp_ref).astype(I32), 1)
    return jnp.maximum((mx * num + den - 1) // den, jnp.where(num > 0, 1, 0))


def _crit_mix(fn, crit_p):
    """[(grid, weight)] for no crit, or no crit / crit mixed with probability crit_p (None: no crit)."""
    if crit_p is None:
        return [(fn(False), 1.0)]
    return [(fn(False), 1.0 - crit_p), (fn(True), crit_p)]


def damage_out(st, b: BL.Belief, pri: BL.Priors, dex, cfg, slot, opp_ref, our_ref, move, crit_p=None, tail=0.0):
    """Our mon `our_ref` uses `move` on the opponent mon (`opp_ref`, sheet `slot`): f32[4] over skeleton x HP-SP x
    defensive-stat SP x rolls."""
    pk = BL.skel_probs(b)[slot]
    php = b.sp[slot, BL.HP]
    pd = b.sp[slot, BL.def_stat(dex, move)]
    w0 = pk[:, None, None, None] * php[None, :, None, None] * pd[None, None, :, None] * jnp.full(16, 1 / 16, F32)
    vals, ws, kos = [], [], []
    for (G, mx), cw in _crit_mix(lambda c: BL.dealt_damage_grid(b, pri, st, dex, cfg, slot, opp_ref, our_ref, move,
                                                                c), crit_p):
        hp_now = _opp_hp_now(st, opp_ref, mx)
        vals.append(100.0 * G.astype(F32) / mx[None, :, None, None].astype(F32))
        ws.append(w0 * cw)
        kos.append(G >= hp_now[None, :, None, None])
    return _wstats(jnp.stack(vals), jnp.stack(ws), jnp.stack(kos), tail)


def _taken_stats(st, b, pri, dex, cfg, slot, opp_ref, our_ref, moves, crit_p, tail):
    """Per (k, j) of moves i32[K, J]: (grid f32 pct [M, K, J, 33, 16], weights over atk-SP x rolls, ko)."""
    our_mx = mget(st.mons.maxhp, our_ref).astype(I32)
    our_hp = mget(st.mons.hp, our_ref).astype(I32)
    pst = jax.vmap(jax.vmap(lambda m: b.sp[slot, BL.off_stat(dex, m)]))(moves)          # [K, J, 33]
    w0 = pst[..., None] * jnp.full(16, 1 / 16, F32)                                     # [K, J, 33, 16]
    vals, ws, kos = [], [], []
    for G, cw in _crit_mix(lambda c: BL.taken_damage_grid(b, pri, st, dex, cfg, slot, opp_ref, our_ref, moves, c),
                           crit_p):
        vals.append(100.0 * G.astype(F32) / jnp.maximum(our_mx, 1).astype(F32))
        ws.append(w0 * cw)
        kos.append(G >= our_hp)
    return jnp.stack(vals), jnp.stack(ws), jnp.stack(kos)


def damage_in(st, b: BL.Belief, pri: BL.Priors, dex, cfg, slot, opp_ref, our_ref, move, crit_p=None, tail=0.0):
    """The opponent mon uses `move` on our mon: f32[4] over the skeletons that carry `move` (renormalised; NaN if
    none) x attacking-stat SP x rolls. Our HP is exact."""
    K = pri.skel_w.shape[1]
    has = jnp.any(pri.skel_moves[b.species[slot]] == move, axis=-1)
    pk = BL.skel_probs(b)[slot] * has
    V, W, KO = _taken_stats(st, b, pri, dex, cfg, slot, opp_ref, our_ref, jnp.full((K, 1), move, I32), crit_p, tail)
    return _wstats(V, W * pk[None, :, None, None, None], KO, tail)


def damage_calc(st, b: BL.Belief, pri: BL.Priors, dex, cfg, our_ref, opp_ref, slot, move, direction="out",
                crit_p=None, tail=0.0):
    """DamageCalc: f32[4] = [min %, median %, max %, P(KO)]. direction (static) "out": our `move` into the opponent;
    "in": the opponent's `move` into us. crit_p (static None or a probability): mix in the crit damage."""
    if direction == "out":
        return damage_out(st, b, pri, dex, cfg, slot, opp_ref, our_ref, move, crit_p, tail)
    if direction == "in":
        return damage_in(st, b, pri, dex, cfg, slot, opp_ref, our_ref, move, crit_p, tail)
    raise ValueError(direction)


def opp_threats(st, b: BL.Belief, pri: BL.Priors, dex, cfg, slot, opp_ref, our_ref, crit_p=None, tail=0.0):
    """Every move of every skeleton of the opponent mon into our mon. Returns dict:
      moves  i32[K, 4]     skeleton move ids (0 = empty)
      p_has  f32[K, 4]     P(the opponent's set contains that move) under the belief
      calc   f32[K, 4, 4]  [min %, median %, max %, P(KO)] for that move, over the skeletons carrying it x
                           attacking-stat SP x rolls (NaN for empty / status slots)
    The (k, j) rows of one move id repeat (the caller dedups by id)."""
    moves = pri.skel_moves[b.species[slot]].astype(I32)                                 # [K, 4]
    K, J = moves.shape
    pk = BL.skel_probs(b)[slot]
    V, W, KO = _taken_stats(st, b, pri, dex, cfg, slot, opp_ref, our_ref, moves, crit_p, tail)
    flat = moves.reshape(-1)
    damaging = (flat > 0) & (dex.move_category[flat] != ids.CAT_STATUS)
    has_k = jax.vmap(lambda m: jnp.any(moves == m, axis=-1))(flat)                       # [KJ, K]
    p_has = jnp.sum(has_k * pk[None, :], axis=-1)
    same = (flat[:, None] == flat[None, :]) & (flat[None, :] > 0)                        # [KJ, KJ']
    wsel = same.reshape(K * J, K, J) * pk[None, :, None]                                 # weight of (k', j')

    def one(i):
        # each skeleton k' counts once per move id (its first slot holding it; sets have distinct moves)
        return _wstats(V, W * wsel[i][None, :, :, None, None], KO, tail)
    calc = jax.vmap(one)(jnp.arange(K * J))
    calc = jnp.where(damaging[:, None], calc, jnp.nan)
    return dict(moves=moves, p_has=p_has.reshape(K, J), calc=calc.reshape(K, J, 4))


def _with_tailwind(st, side):
    sd = st.sides
    bit = jnp.uint32(1) << jnp.uint32(ids.COND_TAILWIND - ids.SIDE_BASE)
    return st.replace(sides=sd.replace(side_cond_bits=sd.side_cond_bits.at[side].set(sd.side_cond_bits[side] | bit)))


def _with_trick_room(st):
    return CO.set_pseudo(st, ids.COND_TRICKROOM, True, jnp.asarray([5, 0, 0]), True)


def speed_sieve(st, b: BL.Belief, pri: BL.Priors, dex, slot, opp_ref, our_ref):
    """SpeedSieve: dict field -> f32[2] = [P(opponent acts first), P(speed tie)] within one priority bracket, over
    skeleton (item: Choice Scarf / Iron Ball; ability: weather / terrain speed abilities) x Spe-SP (other stats at
    the belief mode), with the engine's action speed (getStat('spe') incl. boosts, paralysis, Tailwind; negated
    under Trick Room). A tie counts half in P(first). Fields: "current", "trick_room", "opp_tailwind",
    "our_tailwind" (each variant forces that condition on top of the current board)."""
    species = b.species[slot]
    K = pri.skel_w.shape[1]
    pk = BL.skel_probs(b)[slot]
    pv = b.sp[slot, BL.SPE]
    w = pk[:, None] * pv[None, :]
    w = w / jnp.maximum(jnp.sum(w), 1e-30)
    opp_side, our_side = jnp.asarray(opp_ref, I32) // 4, jnp.asarray(our_ref, I32) // 4

    def probs(s):
        ours = C.action_speed(s, dex, our_ref)

        def spd(k, v):
            h = BL._hyp_state(s, dex, pri, species, opp_ref, k, BL._sp_vec(b, slot, BL.SPE, v))
            return C.action_speed(h, dex, opp_ref)
        S = jax.vmap(lambda k: jax.vmap(lambda v: spd(k, v))(jnp.arange(NSP)))(jnp.arange(K))
        tie = jnp.sum(w * (S == ours))
        return jnp.stack([jnp.sum(w * (S > ours)) + 0.5 * tie, tie])
    return {"current": probs(st), "trick_room": probs(_with_trick_room(st)),
            "opp_tailwind": probs(_with_tailwind(st, opp_side)), "our_tailwind": probs(_with_tailwind(st, our_side))}


def _marginals(p, item, ability, moves, nature):
    NI, NA, NM, NN = len(ids.ITEMS), len(ids.ABILITIES), len(ids.MOVES), len(ids.NATURES)
    return dict(skel_p=p, skel_item=item, skel_ability=ability, skel_moves=moves, skel_nature=nature,
                item=jnp.zeros(NI, F32).at[item].add(p),
                ability=jnp.zeros(NA, F32).at[ability].add(p),
                move=jnp.zeros(NM, F32).at[moves].add(jnp.broadcast_to(p[:, None], moves.shape) * (moves > 0)),
                nature=jnp.zeros(NN, F32).at[nature].add(p))


def stat_prior(pri: BL.Priors, species):
    """StatPrior: the prior's skeleton probabilities and marginals for `species`: dict skel_p f32[K], skel_* ids,
    item / ability / nature f32[N] (probability of each id), move f32[NM] (P(the set contains it)), sp f32[6, 33]."""
    species = jnp.asarray(species, I32)
    K = pri.skel_w.shape[1]
    valid = jnp.arange(K) < pri.skel_n[species]
    p = jnp.where(valid, pri.skel_w[species], 0.0)
    p = p / jnp.maximum(jnp.sum(p), 1e-30)
    d = _marginals(p, pri.skel_item[species], pri.skel_ability[species], pri.skel_moves[species],
                   pri.skel_nature[species])
    d["sp"] = pri.sp_marg[species]
    return d


def stat_posterior(b: BL.Belief, pri: BL.Priors, slot):
    """stat_prior's dict under the current belief for opponent sheet `slot`."""
    species = b.species[slot]
    d = _marginals(BL.skel_probs(b)[slot], pri.skel_item[species], pri.skel_ability[species],
                   pri.skel_moves[species], pri.skel_nature[species])
    d["sp"] = b.sp[slot]
    return d
