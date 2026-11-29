"""Synthetic check of the belief filter (vgcjax/agent/belief.py): a true opponent set (prior skeleton k*, random SP)
in a duel; observations generated from the true board by the calculator (exact engine damage); after each update the
true skeleton must keep positive probability and the posterior on the truth should rise.
The fast variants (belief.damage_taken_fast / damage_dealt_fast, vgcjax/agent/fastcalc.py) must give identical
likelihood grids and beliefs: damage_taken against the slow vmapped grid, damage_dealt against the slow grid computed
row by row (lax.map over skeleton x HP-SP: the fully vmapped 16 x 33 x 33 x 16 engine grid is too big for this
machine). Timings after compilation.

    MEM_CAP_GB=10 bash scripts/memguard.sh env PYTHONPATH=. uv run python scripts/agent/check_belief.py --n 20
"""
import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from vgcjax.agent import belief as BL
from vgcjax.agent import calc as CA
from vgcjax.battle import events as EV
from vgcjax.battle.util import mget
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex
from vgcjax.data import ids
from scripts.agent.check_calc import rand_sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-dealt", type=int, default=5, help="damage_dealt slow-vs-fast trials (slow is ~minutes)")
    ap.add_argument("--priors", default="data/priors/set_priors_bo1.npz")
    a = ap.parse_args()
    pri_np = np.load(a.priors)
    pri = BL.load_priors(a.priors)
    dex = load_dex("impl")
    cfg = EngineConfig(stage="impl", events=False)
    rng = np.random.default_rng(a.seed)
    species = [s for s in range(len(ids.SPECIES)) if pri_np["skel_n"][s] >= 4]

    def prior_sp(s):
        """A spread drawn from the species' per-stat SP marginals (realistic, unlike a uniform random spread)."""
        while True:
            sp = np.array([rng.choice(33, p=pri_np["sp_marg"][s, j] / pri_np["sp_marg"][s, j].sum()) for j in range(6)])
            if sp.sum() <= 66:
                return sp

    def set_of(s, k):
        return dict(species=s, item=int(pri_np["skel_item"][s, k]), ability=int(pri_np["skel_ability"][s, k]),
                    nature=int(pri_np["skel_nature"][s, k]), gender=0, moves=pri_np["skel_moves"][s, k].astype(np.int64),
                    sp=prior_sp(s))

    @jax.jit
    def observe_taken(team, move, roll):          # the opponent (ref 4) hits us (ref 0)
        st = CA.duel_state(dex, team)
        vals, _ = CA.damage_rolls(st, dex, cfg, move, False, u=CA.DEF, t=CA.ATK)
        return vals[roll], st

    @jax.jit
    def upd_apply(b, L, move):
        return BL._apply_joint(b, 0, L, BL.off_stat(dex, move))

    @jax.jit
    def upd_taken_fast(b, st, move, obs):
        return BL.damage_taken_fast(b, pri, st, dex, cfg, 0, CA.DEF, CA.ATK, move, False, obs)

    @jax.jit
    def lik_taken(b, st, move, obs):               # = BL.damage_taken_lik, row by row (engine batch 33 x 16)
        return jax.lax.map(lambda k: jax.vmap(lambda v: BL._taken_point(b, pri, st, dex, cfg, 0, CA.DEF, CA.ATK, move,
                                                                        False, obs, k, v))(jnp.arange(BL.NSP)),
                           jnp.arange(pri.skel_w.shape[1]))

    @jax.jit
    def lik_taken_fast(b, st, move, obs):
        return BL.damage_taken_lik_fast(b, pri, st, dex, cfg, 0, CA.DEF, CA.ATK, move, False, obs)

    @jax.jit
    def observe_dealt(team, move, roll):           # we (ref 0) hit the opponent (ref 4) at full HP
        st = CA.duel_state(dex, team)
        vals, _ = CA.damage_rolls(st, dex, cfg, move, False)
        mx = mget(st.mons.maxhp, CA.DEF).astype(jnp.int32)
        pct, _ = EV.hp_public(jnp.maximum(mx - vals[roll], 0), mx)
        return pct.astype(jnp.int32), st

    @jax.jit
    def lik_dealt_slow(b, st, move, pa):
        K = pri.skel_w.shape[1]

        def row(kh):
            k, h = kh // BL.NSP, kh % BL.NSP
            return jax.vmap(lambda d: BL._dealt_point(b, pri, st, dex, cfg, 0, CA.DEF, CA.ATK, move, False, 100, pa,
                                                      k, h, d))(jnp.arange(BL.NSP))
        return jax.lax.map(row, jnp.arange(K * BL.NSP)).reshape(K, BL.NSP, BL.NSP)

    @jax.jit
    def lik_dealt_fast(b, st, move, pa):
        return BL.damage_dealt_lik_fast(b, pri, st, dex, cfg, 0, CA.DEF, CA.ATK, move, False, 100, pa)

    def timed(f, *args):
        jax.block_until_ready(f(*args))
        t0 = time.time()
        jax.block_until_ready(f(*args))
        return time.time() - t0

    fast = dict(taken_lik_identical=0, taken_belief_identical=0, dealt_trials=0, dealt_lik_identical=0,
                t_taken_slow=0.0, t_taken_fast=0.0, t_dealt_slow=0.0, t_dealt_fast=0.0)
    stats = dict(trials=0, true_alive=0, true_up=0, sp_true_alive=0)
    for _ in range(a.n):
        so, su = int(rng.choice(species)), int(rng.choice(species))
        k_true = int(rng.integers(0, pri_np["skel_n"][so]))
        opp, us = set_of(so, k_true), set_of(su, 0)
        dmg = [m for m in opp["moves"] if m > 0 and dex.move_bp[m] > 0 and int(dex.move_category[m]) != ids.CAT_STATUS]
        if not dmg:
            continue
        move = int(rng.choice(dmg))
        team = CA.team_arrays(us, opp)
        obs, st = observe_taken(team, jnp.asarray(move), jnp.asarray(int(rng.integers(0, 16))))
        if int(obs) <= 0:
            continue
        b0 = BL.init(pri, jnp.asarray([so] * 6))
        p0 = float(BL.skel_probs(b0)[0, k_true])
        L_s = lik_taken(b0, st, jnp.asarray(move), obs)            # slow likelihood, row by row
        b1 = upd_apply(b0, L_s, jnp.asarray(move))                  # = BL.damage_taken (same L, same fold)
        p1 = float(BL.skel_probs(b1)[0, k_true])
        stat = int(BL.off_stat(dex, jnp.asarray(move)))
        sp_true = float(b1.sp[0, stat, int(opp["sp"][stat])])
        stats["trials"] += 1
        stats["true_alive"] += p1 > 0
        stats["true_up"] += p1 >= p0 - 1e-6
        stats["sp_true_alive"] += sp_true > 1e-5
        L_f = lik_taken_fast(b0, st, jnp.asarray(move), obs)
        fast["taken_lik_identical"] += bool(jnp.all(L_s == L_f))
        b1f = upd_taken_fast(b0, st, jnp.asarray(move), obs)
        fast["taken_belief_identical"] += bool(jnp.all(b1f.logw == b1.logw) & jnp.all(b1f.sp == b1.sp))
        fast["t_taken_slow"] += timed(lik_taken, b0, st, jnp.asarray(move), obs)
        fast["t_taken_fast"] += timed(lik_taken_fast, b0, st, jnp.asarray(move), obs)
        # damage_dealt: one of our moves into the opponent
        ours = [m for m in us["moves"] if m > 0 and dex.move_bp[m] > 0 and int(dex.move_category[m]) != ids.CAT_STATUS]
        if ours and fast["dealt_trials"] < a.n_dealt:
            mv2 = jnp.asarray(int(rng.choice(ours)))
            pa, st2 = observe_dealt(team, mv2, jnp.asarray(int(rng.integers(0, 16))))
            Ds, Df = lik_dealt_slow(b0, st2, mv2, pa), lik_dealt_fast(b0, st2, mv2, pa)
            same = bool(jnp.all(Ds == Df))
            fast["dealt_trials"] += 1
            fast["dealt_lik_identical"] += same
            fast["t_dealt_slow"] += timed(lik_dealt_slow, b0, st2, mv2, pa)
            fast["t_dealt_fast"] += timed(lik_dealt_fast, b0, st2, mv2, pa)
            if not same:
                print(f"  DEALT MISMATCH {ids.SPECIES[su]} {ids.MOVES[int(mv2)]} -> {ids.SPECIES[so]}: "
                      f"{int(jnp.sum(Ds != Df))} cells", flush=True)
        print(f"{ids.SPECIES[so]} k*={k_true} {ids.MOVES[move]} dmg={int(obs)}: P(k*) {p0:.3f} -> {p1:.3f}, "
              f"P(sp*={int(opp['sp'][stat])}) = {sp_true:.3f}, off_prior={bool(b1.off_prior[0])}", flush=True)
    print(json.dumps(stats))
    fast["taken_speedup"] = fast["t_taken_slow"] / max(fast["t_taken_fast"], 1e-9)
    fast["dealt_speedup_vs_rowwise_slow"] = fast["t_dealt_slow"] / max(fast["t_dealt_fast"], 1e-9)
    print(json.dumps(fast))


if __name__ == "__main__":
    main()
