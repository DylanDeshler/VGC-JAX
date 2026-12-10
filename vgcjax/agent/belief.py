"""Symbolic Bayesian belief over the opponent's hidden sets (Bo1, closed team sheets).

Per opponent sheet slot i (species known from team preview):
  skeleton belief  logw[i, K]      over K prior set skeletons (item, ability, 4 moves, nature; tools/belief/build_priors)
  SP belief        sp[i, 6, 33]    per-stat marginals over SP 0..32 (hp, atk, def, spa, spd, spe), chaos prior
The joint is factorised b(k) * prod_s b_s(v); every observation depends on the skeleton and at most two SP stats, so its
update is exact on that sub-grid and folded back into the factors (assumed-density filtering):
  reveal(slot, item | ability | move)    hard masks on skeletons (a move outside every skeleton: 'off_prior' flag)
  damage_taken(...)                      the opponent hit our mon (our HP is exact): grid K x atk-SP(33) x 16 rolls,
                                         likelihood = P(roll gives exactly the observed damage)
  damage_dealt(...)                      we hit the opponent (public HP% only): grid K x hp-SP x def-SP x 16 rolls,
                                         likelihood = P(predicted HP% after == observed HP%)
  speed_order(...)                       turn order in one priority bracket: opponent speed per K x spe-SP vs ours
Damage comes from the engine itself (vgcjax/agent/calc.py: exact vs PS), on a hypothetical copy of the real board with
the opponent mon's item / ability / stats replaced by the hypothesis, so field, boosts and status are exact. A
hypothesis the evidence makes impossible gets probability 0 (with an epsilon floor on the factor so a set outside
the prior degrades gracefully instead of zeroing the belief: off_prior is raised when that happens).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from vgcjax.agent import calc as CA
from vgcjax.agent import fastcalc as FC
from vgcjax.battle import common as C
from vgcjax.battle import events as EV
from vgcjax.battle.util import mget, mset
from vgcjax.core import stats as ST
from vgcjax.data import ids

F32, I32 = jnp.float32, jnp.int32
NSP = 33
EPS = 1e-6                   # likelihood floor for a factor (keeps an off-prior truth from zeroing everything)
HP, ATK, DEF, SPA, SPD, SPE = range(6)


@struct.dataclass
class Priors:
    skel_item: jax.Array      # i32[NS, K]
    skel_ability: jax.Array   # i32[NS, K]
    skel_moves: jax.Array     # i32[NS, K, 4]
    skel_nature: jax.Array    # i32[NS, K]
    skel_w: jax.Array         # f32[NS, K]
    skel_n: jax.Array         # i32[NS]
    sp_marg: jax.Array        # f32[NS, 6, 33]


def load_priors(path) -> Priors:
    z = np.load(path)
    return Priors(**{k: jnp.asarray(z[k]) for k in ("skel_item", "skel_ability", "skel_moves", "skel_nature", "skel_w",
                                                     "skel_n", "sp_marg")})


@struct.dataclass
class Belief:
    species: jax.Array        # i32[6] opponent sheet species (team preview)
    logw: jax.Array           # f32[6, K] skeleton log-weights (-inf = ruled out)
    sp: jax.Array             # f32[6, 6, 33] per-stat SP marginals
    off_prior: jax.Array      # bool[6] evidence fell outside the prior's support for this mon
    overflow: jax.Array       # bool an observation was dropped (agent/tracker.py static update budget, lost records)


def init(pri: Priors, species) -> Belief:
    species = jnp.asarray(species, I32)
    K = pri.skel_w.shape[1]
    valid = jnp.arange(K)[None, :] < pri.skel_n[species][:, None]
    logw = jnp.where(valid, jnp.log(jnp.maximum(pri.skel_w[species], 1e-12)), -jnp.inf)
    return Belief(species=species, logw=logw, sp=pri.sp_marg[species], off_prior=jnp.zeros(6, bool),
                  overflow=jnp.zeros((), bool))


def _renorm(logw):
    m = jnp.max(logw, axis=-1, keepdims=True)
    m = jnp.where(jnp.isfinite(m), m, 0.0)
    z = jnp.log(jnp.sum(jnp.exp(logw - m), axis=-1, keepdims=True)) + m
    return logw - z


def skel_probs(b: Belief):
    """f32[6, K]."""
    w = jnp.exp(_renorm(b.logw))
    return jnp.where(jnp.isfinite(b.logw), w, 0.0)


def _mask_update(b: Belief, slot, keep):
    """Hard evidence on skeletons of `slot` (keep: bool[K]); all ruled out -> keep the old weights, flag off_prior."""
    lw = b.logw[slot]
    new = jnp.where(keep, lw, -jnp.inf)
    any_left = jnp.any(jnp.isfinite(new))
    lw2 = jnp.where(any_left, _renorm(new[None])[0], lw)
    return b.replace(logw=b.logw.at[slot].set(lw2), off_prior=b.off_prior.at[slot].set(b.off_prior[slot] | ~any_left))


def reveal_item(b: Belief, pri: Priors, slot, item):
    return _mask_update(b, slot, pri.skel_item[b.species[slot]] == item)


def reveal_ability(b: Belief, pri: Priors, slot, ability):
    return _mask_update(b, slot, pri.skel_ability[b.species[slot]] == ability)


def reveal_move(b: Belief, pri: Priors, slot, move):
    return _mask_update(b, slot, jnp.any(pri.skel_moves[b.species[slot]] == move, axis=-1))


def _apply_joint(b: Belief, slot, lik_k_a, stat_a, lik_full=None, stat_b=None):
    """Fold a likelihood over (skeleton K, SP of stat_a [, SP of stat_b]) into the factors of `slot`.
    lik_k_a: f32[K, 33] (or lik_full: f32[K, 33, 33] over (stat_a, stat_b))."""
    pk = skel_probs(b)[slot]                                        # [K]
    pa = b.sp[slot, stat_a]                                         # [33]
    if lik_full is None:
        joint = pk[:, None] * pa[None, :] * jnp.maximum(lik_k_a, 0.0)
    else:
        pb = b.sp[slot, stat_b]
        joint = pk[:, None, None] * pa[None, :, None] * pb[None, None, :] * jnp.maximum(lik_full, 0.0)
    z = jnp.sum(joint)
    ok = z > 0
    if lik_full is None:
        new_k, new_a = jnp.sum(joint, axis=1), jnp.sum(joint, axis=0)
    else:
        new_k, new_a, new_b = jnp.sum(joint, axis=(1, 2)), jnp.sum(joint, axis=(0, 2)), jnp.sum(joint, axis=(0, 1))
    zk = jnp.maximum(jnp.sum(new_k), 1e-30)
    lw = jnp.where(new_k > 0, jnp.log(jnp.maximum(new_k / zk, 1e-30)), -jnp.inf)
    lw = jnp.where(ok, lw, b.logw[slot])
    sp = b.sp.at[slot, stat_a].set(jnp.where(ok, (new_a + EPS) / jnp.sum(new_a + EPS), pa))
    if lik_full is not None:
        sp = sp.at[slot, stat_b].set(jnp.where(ok, (new_b + EPS) / jnp.sum(new_b + EPS), b.sp[slot, stat_b]))
    return b.replace(logw=b.logw.at[slot].set(lw), sp=sp, off_prior=b.off_prior.at[slot].set(b.off_prior[slot] | ~ok))



def off_stat(dex, move):
    """Belief stat index (HP = 0) of the attacking stat: overrideOffensiveStat (Body Press) or Atk / SpA by category
    (PS sim/battle-actions.ts getDamage; battle/damage.py raw_stats)."""
    ovr = dex.move_override_off_stat[move].astype(I32)
    return jnp.where(ovr > 0, ovr, jnp.where(dex.move_category[move] == ids.CAT_PHYSICAL, ATK, SPA))


def def_stat(dex, move):
    """Belief stat index of the defending stat: overrideDefensiveStat (Psyshock) or Def / SpD by category."""
    ovr = dex.move_override_def_stat[move].astype(I32)
    return jnp.where(ovr > 0, ovr, jnp.where(dex.move_category[move] == ids.CAT_PHYSICAL, DEF, SPD))

# ------------------------------------------------------------------ hypothetical boards
def _hyp_state(st, dex, pri: Priors, species, opp_ref, k, sp6, nature=None, item_ovr=-1, ability_ovr=-1):
    """The real board with the opponent mon `opp_ref` replaced by skeleton k (item, ability, nature) and SP spread
    sp6 (hp kept at the same fraction of the new max hp: the public percentage). item_ovr / ability_ovr >= 0 replace
    the skeleton's (a publicly lost item: 0; a mega / forme ability)."""
    item = jnp.where(jnp.asarray(item_ovr) >= 0, item_ovr, pri.skel_item[species, k])
    ab = jnp.where(jnp.asarray(ability_ovr) >= 0, ability_ovr, pri.skel_ability[species, k])
    nat = pri.skel_nature[species, k] if nature is None else nature
    frac_num, frac_den = mget(st.mons.hp, opp_ref).astype(I32), jnp.maximum(mget(st.mons.maxhp, opp_ref).astype(I32), 1)
    st = CA.set_item(CA.set_ability(st, opp_ref, ab), opp_ref, item)
    maxhp, stats = ST.calc_stats(dex.species_base_stats[mget(st.mons.species, opp_ref).astype(I32)], sp6,
                                 dex.nature_plus[nat], dex.nature_minus[nat])
    m = st.mons
    hp = jnp.maximum((maxhp * frac_num + frac_den - 1) // frac_den, jnp.where(frac_num > 0, 1, 0))
    return st.replace(mons=m.replace(stats=mset(m.stats, opp_ref, stats.astype(m.stats.dtype), True),
                                     maxhp=mset(m.maxhp, opp_ref, jnp.asarray(maxhp, m.maxhp.dtype), True),
                                     hp=mset(m.hp, opp_ref, jnp.asarray(hp, m.hp.dtype), True)))


def _sp_vec(b: Belief, slot, stat, v):
    """A spread with `stat` = v and every other stat at its current belief mode."""
    modes = jnp.argmax(b.sp[slot], axis=-1).astype(I32)
    return modes.at[stat].set(v)


def _taken_point(b, pri, st, dex, cfg, slot, opp_ref, our_ref, move, crit, observed, k, v):
    """Slow likelihood of one (skeleton k, attacking-stat SP v) grid point (the engine per point)."""
    sp6 = _sp_vec(b, slot, off_stat(dex, move), v)
    h = _hyp_state(st, dex, pri, b.species[slot], opp_ref, k, sp6)
    vals, _ = CA.damage_rolls(h, dex, cfg, move, crit, u=opp_ref, t=our_ref)
    return jnp.mean((vals == observed).astype(F32))


def _dealt_obs(vals, mx, pct_before, pct_after):
    """P(observed public HP% after | damage rolls vals, max hp mx): an HP consistent with the shown percentage
    before, minus the damage, shown as a percentage within 1 of the observed one."""
    hp0 = (pct_before * mx + 99) // 100
    after = jnp.maximum(hp0 - vals, 0)
    pct, _ = EV.hp_public(after, mx)
    return jnp.mean((jnp.abs(pct.astype(I32) - pct_after) <= 1).astype(F32))


def _dealt_point(b, pri, st, dex, cfg, slot, opp_ref, our_ref, move, crit, pct_before, pct_after, k, h, d):
    """Slow likelihood of one (skeleton k, HP-SP h, defensive-stat SP d) grid point."""
    sp6 = _sp_vec(b, slot, def_stat(dex, move), d).at[HP].set(h)
    hs = _hyp_state(st, dex, pri, b.species[slot], opp_ref, k, sp6)
    mx = mget(hs.mons.maxhp, opp_ref).astype(I32)
    vals, _ = CA.damage_rolls(hs, dex, cfg, move, crit, u=our_ref, t=opp_ref)
    return _dealt_obs(vals, mx, pct_before, pct_after)


def damage_taken_lik(b: Belief, pri: Priors, st, dex, cfg, slot, opp_ref, our_ref, move, crit, observed):
    """f32[K, 33] likelihood of damage_taken (slow: the engine per grid point and roll)."""
    K = pri.skel_w.shape[1]
    lik = lambda k, v: _taken_point(b, pri, st, dex, cfg, slot, opp_ref, our_ref, move, crit, observed, k, v)  # noqa
    return jax.vmap(lambda k: jax.vmap(lambda v: lik(k, v))(jnp.arange(NSP)))(jnp.arange(K))


def damage_dealt_lik(b: Belief, pri: Priors, st, dex, cfg, slot, opp_ref, our_ref, move, crit, pct_before,
                     pct_after):
    """f32[K, 33 hp, 33 def] likelihood of damage_dealt (slow)."""
    K = pri.skel_w.shape[1]

    def lik(k, h, d):
        return _dealt_point(b, pri, st, dex, cfg, slot, opp_ref, our_ref, move, crit, pct_before, pct_after, k, h, d)
    return jax.vmap(lambda k: jax.vmap(lambda h: jax.vmap(lambda d: lik(k, h, d))(jnp.arange(NSP)))(jnp.arange(NSP)))(
        jnp.arange(K))


def damage_taken(b: Belief, pri: Priors, st, dex, cfg, slot, opp_ref, our_ref, move, crit, observed, spread=False,
                 item_ovr=-1, ability_ovr=-1):
    """The opponent mon (sheet `slot`, battle ref `opp_ref`) hit our mon `our_ref` with `move` (crit known from the
    '-crit' line, spread modifier from '[spread]') for exactly `observed` hp. Grid: skeleton K x attacking-stat SP
    (Atk / SpA by the move's category). `st` must hold only public opponent data (agent/tracker.py public_board)."""
    species = b.species[slot]
    stat = off_stat(dex, move)                     # Body Press: Def; Foul Play reads ours (likelihood flat in v)
    K = pri.skel_w.shape[1]

    def lik(k, v):
        sp6 = _sp_vec(b, slot, stat, v)
        h = _hyp_state(st, dex, pri, species, opp_ref, k, sp6, item_ovr=item_ovr, ability_ovr=ability_ovr)
        vals, _ = CA.damage_rolls(h, dex, cfg, move, crit, u=opp_ref, t=our_ref, spread=spread)
        return jnp.mean((vals == observed).astype(F32))
    L = jax.vmap(lambda k: jax.vmap(lambda v: lik(k, v))(jnp.arange(NSP)))(jnp.arange(K))
    return _apply_joint(b, slot, L, stat)


def damage_dealt(b: Belief, pri: Priors, st, dex, cfg, slot, opp_ref, our_ref, move, crit, pct_before, pct_after,
                 spread=False, item_ovr=-1, ability_ovr=-1):
    """Our mon hit the opponent mon for a public HP% change pct_before -> pct_after. Grid: skeleton K x HP-SP x
    defensive-stat SP (Def / SpD by category, or the move's overrideDefensiveStat). The (skeleton, HP-SP) grid runs
    in sequential chunks of 16 (lax.map batch_size), so one vmapped batch is 16 x 33 x 16 damage calcs (the size of
    a whole damage_taken update), not K x 33 x 33 x 16."""
    species = b.species[slot]
    dstat = def_stat(dex, move)                    # Psyshock / Psystrike: Def
    K = pri.skel_w.shape[1]

    def lik(k, h, d):
        sp6 = _sp_vec(b, slot, dstat, d).at[HP].set(h)
        hs = _hyp_state(st, dex, pri, species, opp_ref, k, sp6, item_ovr=item_ovr, ability_ovr=ability_ovr)
        mx = mget(hs.mons.maxhp, opp_ref).astype(I32)
        hp0 = (pct_before * mx + 99) // 100                             # an HP consistent with the shown percentage
        vals, _ = CA.damage_rolls(hs, dex, cfg, move, crit, u=our_ref, t=opp_ref, spread=spread)
        after = jnp.maximum(hp0 - vals, 0)
        pct, _ = EV.hp_public(after, mx)
        return jnp.mean((jnp.abs(pct.astype(I32) - pct_after) <= 1).astype(F32))
    L = jax.lax.map(lambda i: jax.vmap(lambda d: lik(i // NSP, i % NSP, d))(jnp.arange(NSP)), jnp.arange(K * NSP),
                    batch_size=16).reshape(K, NSP, NSP)                 # [K, hp, def]
    return _apply_joint(b, slot, None, HP, L, dstat)


# ------------------------------------------------------------------ fast variants (vgcjax/agent/fastcalc.py)
def _row_fallback(L, mode, rows):
    """Replace row k of L by rows[mode[k] - 1](k) where mode[k] > 0. Only rows needing it are recomputed: a
    lax.cond on 'any' (free when nothing needs it), then lax.map over K with a per-row lax.switch (under an outer
    vmap both lower to selects: every branch runs)."""
    def fix(L):
        def one(k):
            return jax.lax.switch(mode[k], [lambda k: L[k]] + list(rows), k)
        return jax.lax.map(one, jnp.arange(L.shape[0]))
    return jax.lax.cond(jnp.any(mode > 0), fix, lambda L: L, L)


def _opp_stats(st, dex, opp_ref, nat, sp6):
    """(maxhp, stored stats i32[5]) of the opponent mon for a spread and nature."""
    return ST.calc_stats(dex.species_base_stats[mget(st.mons.species, opp_ref).astype(I32)], sp6,
                         dex.nature_plus[nat], dex.nature_minus[nat])


def taken_damage_grid(b: Belief, pri: Priors, st, dex, cfg, slot, opp_ref, our_ref, moves, crit, spread=False, item_ovr=-1, ability_ovr=-1, fallback=True):
    """Damage of the opponent mon into our mon: i32[K, J, 33, 16] over skeleton k, moves[k, j] (i32[K, J]),
    the move's attacking-stat SP (off_stat; other stats at the belief mode) and the 16 rolls, via fastcalc: one event
    chain per (k, j) at the mode spread, the formula over the 33 values. A (k, j) whose chain fails
    fastcalc.self_check is recomputed with the engine per point (nothing on this grid changes an HP); fallback=False
    keeps the fast values there (RL rollouts: under vmap every fallback branch would run)."""
    species = b.species[slot]
    K, J = moves.shape
    modes = jnp.argmax(b.sp[slot], axis=-1).astype(I32)
    ours5 = mget(st.mons.stats, our_ref).astype(I32)
    our_mx = mget(st.mons.maxhp, our_ref).astype(I32)

    def per(kj):
        k, mv = kj // J, moves.reshape(-1)[kj]
        stat = off_stat(dex, mv)
        h = _hyp_state(st, dex, pri, species, opp_ref, k, modes, item_ovr=item_ovr, ability_ovr=ability_ovr)
        P = FC.parts(h, dex, cfg, mv, crit, u=opp_ref, t=our_ref, spread=spread)
        nat = pri.skel_nature[species, k]

        def f(v):
            _, s5 = _opp_stats(st, dex, opp_ref, nat, modes.at[stat].set(v))
            return FC.rolls(dex, cfg, mv, P, s5, ours5, our_mx)[0]
        return jax.vmap(f)(jnp.arange(NSP)), FC.needs_slow(h, dex, mv, P, u=opp_ref, t=our_ref)
    G, slow = jax.vmap(per)(jnp.arange(K * J))
    live = jnp.repeat(jnp.isfinite(b.logw[slot]), J) & (moves.reshape(-1) > 0)
    mode = (slow & live).astype(I32)

    def slow_row(kj):
        k, mv = kj // J, moves.reshape(-1)[kj]
        stat = off_stat(dex, mv)

        def f(v):
            h = _hyp_state(st, dex, pri, species, opp_ref, k, modes.at[stat].set(v), item_ovr=item_ovr,
                           ability_ovr=ability_ovr)
            return CA.damage_rolls(h, dex, cfg, mv, crit, u=opp_ref, t=our_ref, spread=spread)[0]
        return jax.vmap(f)(jnp.arange(NSP))
    if not fallback:
        return G.reshape(K, J, NSP, 16)
    return _row_fallback(G, mode, [slow_row]).reshape(K, J, NSP, 16)


def dealt_damage_grid(b: Belief, pri: Priors, st, dex, cfg, slot, opp_ref, our_ref, move, crit, spread=False, item_ovr=-1, ability_ovr=-1, fallback=True):
    """Damage of our `move` into the opponent mon: (dmg i32[K, 33 hp-SP, 33 def-SP, 16], maxhp i32[33 hp-SP]) via
    fastcalc (one event chain per skeleton at the mode spread). A skeleton whose chain reads the opponent's HP
    (Multiscale; Hard Press / Super Fang / Endeavor) gets one chain per HP-SP value instead (exact: on this grid the
    HP is a function of the HP-SP alone); a failed fastcalc.self_check gets the engine per point. fallback=False keeps
    the mode-spread chain for every row (approximate only for HP-reading effects and self_check failures)."""
    species = b.species[slot]
    dstat = def_stat(dex, move)
    K = pri.skel_w.shape[1]
    modes = jnp.argmax(b.sp[slot], axis=-1).astype(I32)
    ours5 = mget(st.mons.stats, our_ref).astype(I32)

    def row_over_d(P, nat, hsp):
        def f(d):
            mx, s5 = _opp_stats(st, dex, opp_ref, nat, modes.at[dstat].set(d).at[HP].set(hsp))
            return FC.rolls(dex, cfg, move, P, ours5, s5, mx)[0]
        return jax.vmap(f)(jnp.arange(NSP))

    def per_k(k):
        h = _hyp_state(st, dex, pri, species, opp_ref, k, modes, item_ovr=item_ovr, ability_ovr=ability_ovr)
        P = FC.parts(h, dex, cfg, move, crit, u=our_ref, t=opp_ref, spread=spread)
        nat = pri.skel_nature[species, k]
        G = jax.vmap(lambda hsp: row_over_d(P, nat, hsp))(jnp.arange(NSP))
        dep = FC.hp_dependent(h, our_ref, opp_ref, move, vary_target_hp=True)
        bad = ~FC.self_check(dex, move, P)
        return G, jnp.where(bad, 2, jnp.where(dep, 1, 0))
    G, mode = jax.vmap(per_k)(jnp.arange(K))
    mode = jnp.where(jnp.isfinite(b.logw[slot]), mode, 0)

    def per_hp_row(k):
        nat = pri.skel_nature[species, k]

        def g(hsp):
            h = _hyp_state(st, dex, pri, species, opp_ref, k, modes.at[HP].set(hsp), item_ovr=item_ovr,
                           ability_ovr=ability_ovr)
            return row_over_d(FC.parts(h, dex, cfg, move, crit, u=our_ref, t=opp_ref, spread=spread), nat, hsp)
        return jax.vmap(g)(jnp.arange(NSP))

    def slow_row(k):                       # lax.map over HP-SP: an engine batch of 33 x 16, not 33 x 33 x 16
        def g(hsp):
            def f(d):
                hs = _hyp_state(st, dex, pri, species, opp_ref, k, modes.at[dstat].set(d).at[HP].set(hsp),
                                item_ovr=item_ovr, ability_ovr=ability_ovr)
                return CA.damage_rolls(hs, dex, cfg, move, crit, u=our_ref, t=opp_ref, spread=spread)[0]
            return jax.vmap(f)(jnp.arange(NSP))
        return jax.lax.map(g, jnp.arange(NSP))
    if fallback:
        G = _row_fallback(G, mode, [per_hp_row, slow_row])
    mx = jax.vmap(lambda hsp: _opp_stats(st, dex, opp_ref, 0, modes.at[HP].set(hsp))[0])(jnp.arange(NSP))
    return G, mx.astype(I32)


def damage_taken_lik_fast(b: Belief, pri: Priors, st, dex, cfg, slot, opp_ref, our_ref, move, crit, observed, spread=False, item_ovr=-1, ability_ovr=-1, fallback=True):
    """damage_taken_lik via taken_damage_grid (identical values with fallback)."""
    K = pri.skel_w.shape[1]
    G = taken_damage_grid(b, pri, st, dex, cfg, slot, opp_ref, our_ref, jnp.full((K, 1), move, I32), crit,
                          spread=spread, item_ovr=item_ovr, ability_ovr=ability_ovr, fallback=fallback)
    return jnp.mean((G[:, 0] == observed).astype(F32), axis=-1)


def damage_dealt_lik_fast(b: Belief, pri: Priors, st, dex, cfg, slot, opp_ref, our_ref, move, crit, pct_before,
                          pct_after, spread=False, item_ovr=-1, ability_ovr=-1, fallback=True):
    """damage_dealt_lik via dealt_damage_grid (identical values with fallback)."""
    G, mx = dealt_damage_grid(b, pri, st, dex, cfg, slot, opp_ref, our_ref, move, crit, spread=spread,
                              item_ovr=item_ovr, ability_ovr=ability_ovr, fallback=fallback)
    return jax.vmap(lambda Gk: jax.vmap(lambda Gh, m: jax.vmap(lambda v: _dealt_obs(v, m, pct_before, pct_after))(Gh))(
        Gk, mx))(G)


def damage_taken_fast(b: Belief, pri: Priors, st, dex, cfg, slot, opp_ref, our_ref, move, crit, observed, spread=False, item_ovr=-1, ability_ovr=-1, fallback=True):
    """damage_taken with the fastcalc likelihood (identical result with fallback)."""
    L = damage_taken_lik_fast(b, pri, st, dex, cfg, slot, opp_ref, our_ref, move, crit, observed, spread=spread,
                              item_ovr=item_ovr, ability_ovr=ability_ovr, fallback=fallback)
    return _apply_joint(b, slot, L, off_stat(dex, move))


def damage_dealt_fast(b: Belief, pri: Priors, st, dex, cfg, slot, opp_ref, our_ref, move, crit, pct_before,
                      pct_after, spread=False, item_ovr=-1, ability_ovr=-1, fallback=True):
    """damage_dealt with the fastcalc likelihood (identical result with fallback)."""
    L = damage_dealt_lik_fast(b, pri, st, dex, cfg, slot, opp_ref, our_ref, move, crit, pct_before, pct_after,
                              spread=spread, item_ovr=item_ovr, ability_ovr=ability_ovr, fallback=fallback)
    return _apply_joint(b, slot, None, HP, L, def_stat(dex, move))


def speed_lik(b: Belief, pri: Priors, st, dex, slot, opp_ref, our_ref, opp_first, item_ovr=-1, ability_ovr=-1):
    """f32[K, 33] likelihood of a speed order (speed_order) over skeleton x Spe-SP."""
    species = b.species[slot]
    K = pri.skel_w.shape[1]
    ours = C.action_speed(st, dex, our_ref)

    def lik(k, v):
        h = _hyp_state(st, dex, pri, species, opp_ref, k, _sp_vec(b, slot, SPE, v), item_ovr=item_ovr,
                       ability_ovr=ability_ovr)
        spd = C.action_speed(h, dex, opp_ref)
        return jnp.where(opp_first, spd >= ours, spd <= ours).astype(F32)   # ties: either order possible
    return jax.vmap(lambda k: jax.vmap(lambda v: lik(k, v))(jnp.arange(NSP)))(jnp.arange(K))


def speed_order(b: Belief, pri: Priors, st, dex, slot, opp_ref, our_ref, opp_first, item_ovr=-1, ability_ovr=-1):
    """Within one priority bracket the opponent mon moved before (opp_first) or after our mon, with no unseen speed
    effects (the caller checks Trick Room / Quick Claw-type cases). Opponent speed per skeleton x Spe-SP via the
    engine's action speed (item: Choice Scarf / Iron Ball, abilities, boosts, paralysis all from the hypothesis)."""
    L = speed_lik(b, pri, st, dex, slot, opp_ref, our_ref, opp_first, item_ovr=item_ovr, ability_ovr=ability_ovr)
    return _apply_joint(b, slot, L, SPE)


# ------------------------------------------------------------------ features for the policy
def features(b: Belief, pri: Priors, dex):
    """Per opponent sheet slot: skeleton probabilities (K), P(item = each skeleton item) folded into the skeleton
    axis, expected SP per stat (6), SP std (6), expected stats need the species base: f32[6, K + 12 + 1]."""
    pk = skel_probs(b)                                                  # [6, K]
    v = jnp.arange(NSP, dtype=F32)
    mean = jnp.sum(b.sp * v, axis=-1)                                   # [6, 6]
    std = jnp.sqrt(jnp.maximum(jnp.sum(b.sp * v ** 2, axis=-1) - mean ** 2, 0.0))
    return jnp.concatenate([pk, mean / 32.0, std / 16.0, b.off_prior[:, None].astype(F32)], axis=-1)
