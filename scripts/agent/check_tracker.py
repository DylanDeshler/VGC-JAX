"""Synthetic check of the rollout belief glue (vgcjax/agent/tracker.py belief_step) without the engine step.

A duel board (agent/calc.py duel_state: our mon at ref 0, the opponent's at ref 4) holds a true opponent set (prior
skeleton k*, a spread drawn from the SP marginals). One decision's PublicEvents are written by hand from what the
engine's own calculator says the true board does, then folded with battle/revealed.py exactly as the engine step
does under closed_sheets, and belief_step runs on (state_before, state_after):
  taken   the opponent's MOVE line, '-crit' (sometimes), our DAMAGE line, our exact HP loss in state_after; our own
          damaging MOVE line before or after it in true speed order (speed_order) when the brackets match;
  dealt   our MOVE line and the opponent's DAMAGE line with its public HP% (damage_dealt).
Checks: the true skeleton keeps positive probability, the true SP of each updated stat stays possible, the move
reveal masks exactly the skeletons without that move, every damage update was applied (its SP marginal
moved), and no off_prior / overflow flags.
Each mode compiles one belief_step variant (only get_damage + the belief maths; never the engine step):

    MEM_CAP_GB=6 bash scripts/memguard.sh env PYTHONPATH=. uv run python scripts/agent/check_tracker.py --mode taken
    MEM_CAP_GB=6 bash scripts/memguard.sh env PYTHONPATH=. uv run python scripts/agent/check_tracker.py --mode dealt
--pooled also compiles tracker.pooled_update (taken, dealt and speed grids: more memory) and requires it to give the
same belief as belief_step(fast=True, fallback=False), the per-battle RL path it replaces.
"""
import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from vgcjax.agent import belief as BL
from vgcjax.agent import calc as CA
from vgcjax.agent import tracker as TR
from vgcjax.battle import common as C
from vgcjax.battle import events as EV
from vgcjax.battle import revealed as RV
from vgcjax.battle.util import mget, mset
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex
from vgcjax.data import ids

US, OPP = CA.ATK, CA.DEF                     # refs 0 / 4; player 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("taken", "dealt"), default="taken")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--priors", default="data/priors/set_priors_bo1.npz")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--pooled", action="store_true", help="also run tracker.pooled_update (the RL batch path) on the "
                    "same decision and require the same belief as belief_step(fast=True, fallback=False)")
    a = ap.parse_args()
    pz = np.load(a.priors)
    pri = BL.load_priors(a.priors)
    dex = load_dex("impl")
    cfg = EngineConfig(stage="impl", closed_sheets=True)
    rng = np.random.default_rng(a.seed)
    species = [s for s in range(len(ids.SPECIES)) if pz["skel_n"][s] >= 4]

    def prior_sp(s):
        while True:
            sp = np.array([rng.choice(33, p=pz["sp_marg"][s, j] / pz["sp_marg"][s, j].sum()) for j in range(6)])
            if sp.sum() <= 66:
                return sp

    def set_of(s, k):
        return dict(species=s, item=int(pz["skel_item"][s, k]), ability=int(pz["skel_ability"][s, k]),
                    nature=int(pz["skel_nature"][s, k]), gender=0, moves=pz["skel_moves"][s, k].astype(np.int64),
                    sp=prior_sp(s))

    def calc_ok(m):
        return (m > 0 and int(dex.move_bp[m]) > 0 and int(dex.move_category[m]) != ids.CAT_STATUS
                and int(dex.move_fixed_damage[m]) == 0 and int(dex.move_ohko[m]) == 0)

    def speed_ok(m):
        return (calc_ok(m) and int(dex.move_drain[m, 0]) == 0 and int(dex.move_type[m]) != ids.TYPE_FLYING
                and m != RV.mid("grassyglide"))

    @jax.jit
    def board(team):
        return CA.duel_state(dex, team)

    @jax.jit
    def rolls(st, move, crit, u, t):
        return CA.damage_rolls(st, dex, cfg, move, crit, u=u, t=t)[0]

    @jax.jit
    def speeds(st):
        return C.action_speed(st, dex, US), C.action_speed(st, dex, OPP)

    caps = dict(taken=dict(n_taken=1, n_dealt=0, n_speed=1), dealt=dict(n_taken=0, n_dealt=1, n_speed=0))[a.mode]

    @jax.jit
    def step(b, st0, st1):
        return TR.belief_step(b, pri, st0, st1, EV.new_this_step(st1), 0, cfg, dex, **caps)

    @jax.jit
    def step_fast(b, st0, st1):
        return TR.belief_step(b, pri, st0, st1, EV.new_this_step(st1), 0, cfg, dex, fast=True, fallback=False, **caps)

    @jax.jit
    def step_pooled(b, st0, st1):
        # batch of 2 battles (the same decision twice) x 2 players; player 0's belief is the one checked
        e2 = lambda x: jnp.stack([x, x])                                            # noqa: E731
        bel = jax.tree_util.tree_map(lambda x: jnp.stack([e2(x), e2(x)]), b)          # [B=2, 2]
        out = TR.pooled_update(bel, pri, jax.tree_util.tree_map(e2, st0), jax.tree_util.tree_map(e2, st1),
                               jax.vmap(EV.new_this_step)(jax.tree_util.tree_map(e2, st1)), cfg, dex)
        return jax.tree_util.tree_map(lambda x: x[1, 0], out)

    def after(st0, lines, hp_ref=None, new_hp=None):
        """state_after: st0 + the decision's records (HP set before its DAMAGE line), folded as the engine does."""
        st = st0.replace(events=st0.events.replace(step_start=st0.events.count))
        for ln in lines:
            if ln[0] == "hp":
                m = st.mons
                st = st.replace(mons=m.replace(hp=mset(m.hp, hp_ref, jnp.asarray(new_hp, m.hp.dtype), True)))
                st = EV.emit_hp(st, True, EV.EV_DAMAGE, hp_ref)
            else:
                st = EV.emit(st, True, *ln[1:])
        return RV.update(st, dex)

    stats = dict(trials=0, true_alive=0, true_up=0, sp_alive=0, reveal_ok=0, speed_used=0, spe_alive=0, flags=0,
                 applied=0)
    tries = 0
    while stats["trials"] < a.n and tries < 20 * a.n:
        tries += 1
        so, su = int(rng.choice(species)), int(rng.choice(species))
        k_true = int(rng.integers(0, pz["skel_n"][so]))
        opp, us = set_of(so, k_true), set_of(su, int(rng.integers(0, pz["skel_n"][su])))
        st0 = board(CA.team_arrays(us, opp))
        b0 = BL.init(pri, jnp.asarray([so] * 6))
        p0 = float(BL.skel_probs(b0)[0, k_true])
        crit = bool(rng.random() < 0.2)
        if a.mode == "taken":
            cands = [m for m in opp["moves"] if calc_ok(int(m))]
            if not cands:
                continue
            move = int(rng.choice(cands))
            vals = np.asarray(rolls(st0, move, crit, OPP, US))
            hp0 = int(mget(st0.mons.hp, US))
            dmg = int(vals[int(rng.integers(0, 16))])
            if dmg <= 0 or dmg >= hp0:
                continue
            lines = [("e", EV.EV_MOVE, OPP, US, move)] + ([("e", EV.EV_CRIT, US)] if crit else []) + [("hp",)]
            # our damaging move in the same priority bracket, in true speed order (ties skipped)
            ours = [m for m in us["moves"] if speed_ok(int(m)) and int(dex.move_priority[m]) == int(dex.move_priority[move])]
            s_us, s_opp = map(int, speeds(st0))
            sp_case = bool(ours) and speed_ok(move) and s_us != s_opp and \
                not bool(TR._can_have(dex, jnp.asarray(so), ("quickdraw", "stall")))
            if sp_case:
                mine = ("e", EV.EV_MOVE, US, OPP, int(ours[0]))
                lines = lines + [mine] if s_opp > s_us else [mine] + lines
            st1 = after(st0, lines, US, hp0 - dmg)
            stat = int(BL.off_stat(dex, jnp.asarray(move)))
            upd = [stat] + ([BL.SPE] if sp_case else [])
        else:
            cands = [m for m in us["moves"] if calc_ok(int(m))]
            if not cands:
                continue
            move = int(rng.choice(cands))
            vals = np.asarray(rolls(st0, move, crit, US, OPP))
            hp0 = int(mget(st0.mons.hp, OPP))
            dmg = int(vals[int(rng.integers(0, 16))])
            if dmg <= 0:
                continue
            lines = [("e", EV.EV_MOVE, US, OPP, move)] + ([("e", EV.EV_CRIT, OPP)] if crit else []) + [("hp",)]
            st1 = after(st0, lines, OPP, max(hp0 - dmg, 0))
            upd = [BL.HP, int(BL.def_stat(dex, jnp.asarray(move)))]
            sp_case = False
        if a.debug:
            ev = EV.new_this_step(st1)
            c = jax.jit(lambda st0, r, v: TR.scan_events(st0, r, v, 0, dex))(st0, *ev)
            print({k: np.asarray(v).tolist() for k, v in c.items() if k in ("tk", "dl", "mvr", "hpchg", "speed_bad",
                                                                            "over")})
            print(np.asarray(ev[0])[np.asarray(ev[1])].tolist())
        b1 = jax.block_until_ready(step(b0, st0, st1))
        if a.pooled:
            bf, bp = step_fast(b0, st0, st1), step_pooled(b0, st0, st1)
            same = bool(np.array_equal(np.isfinite(np.asarray(bf.logw)), np.isfinite(np.asarray(bp.logw)))) and \
                bool(np.allclose(np.where(np.isfinite(bf.logw), bf.logw, 0), np.where(np.isfinite(bp.logw), bp.logw, 0),
                                 atol=1e-5)) and bool(np.allclose(bf.sp, bp.sp, atol=1e-6)) and \
                bool(bf.overflow == bp.overflow) and bool(np.array_equal(bf.off_prior, bp.off_prior))
            stats["pooled_same"] = stats.get("pooled_same", 0) + same
            if not same:
                print("POOLED MISMATCH", float(np.nanmax(np.abs(np.asarray(bf.sp) - np.asarray(bp.sp)))),
                      bool(bf.overflow), bool(bp.overflow))
        p1 = float(BL.skel_probs(b1)[0, k_true])
        # the reveal: the opponent's move (taken mode) masks the skeletons that lack it
        lw = np.asarray(b1.logw[0])
        if a.mode == "taken":
            has = (pz["skel_moves"][so] == move).any(axis=1) & (np.arange(lw.shape[0]) < pz["skel_n"][so])
            reveal_ok = bool(np.all(np.isfinite(lw) <= has)) and bool(np.isfinite(lw[k_true]))
        else:
            reveal_ok = bool(np.allclose(np.asarray(b1.logw[1:]), np.asarray(b0.logw[1:]), equal_nan=True))
        sp_alive = all(float(b1.sp[0, s, int(opp["sp"][s])]) > 1e-5 for s in upd)
        # the damage update moved its stat's marginal (a speed order can be legitimately uninformative: every spread
        # of the surviving skeletons on the same side of our speed)
        dmg_stats = upd[:1] if a.mode == "taken" else upd
        applied = all(not np.allclose(np.asarray(b1.sp[0, s]), np.asarray(b0.sp[0, s])) for s in dmg_stats)
        if a.debug:
            print("sp change per updated stat", [(s, float(np.abs(np.asarray(b1.sp[0, s]) - np.asarray(b0.sp[0, s])).max()))
                                                 for s in upd], "speeds", list(map(int, speeds(st0))))
        flags = bool(b1.off_prior[0]) or bool(b1.overflow)
        stats["trials"] += 1
        stats["true_alive"] += p1 > 0
        stats["true_up"] += p1 >= p0 - 1e-6
        stats["sp_alive"] += sp_alive
        stats["reveal_ok"] += reveal_ok
        stats["speed_used"] += sp_case
        stats["spe_alive"] += (not sp_case) or float(b1.sp[0, BL.SPE, int(opp["sp"][BL.SPE])]) > 1e-5
        stats["flags"] += flags
        stats["applied"] += applied
        print(f"{a.mode}: {ids.SPECIES[so]} k*={k_true} vs {ids.SPECIES[su]} {ids.MOVES[move]} dmg={dmg} crit={crit} "
              f"speed={sp_case}: P(k*) {p0:.3f} -> {p1:.3f} sp*_alive={sp_alive} reveal_ok={reveal_ok} "
              f"applied={applied} flags={flags}", flush=True)
    print(json.dumps(stats))
    bad = stats["trials"] - min(stats["true_alive"], stats["sp_alive"], stats["reveal_ok"], stats["spe_alive"],
                                stats["applied"])
    if a.pooled:
        bad += stats["trials"] - stats.get("pooled_same", 0)
    raise SystemExit(1 if bad or stats["flags"] else 0)


if __name__ == "__main__":
    main()
