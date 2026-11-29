"""Exercise the agent tools (vgcjax/agent/tools.py) on prior-sampled duels.

Consistency check: with the belief collapsed onto the true opponent set (one skeleton, one-hot SP factors),
damage_calc must reproduce calc.damage_rolls on the true board exactly (min / max % of the 16 rolls, P(KO)), both
directions; speed_sieve's "current" must match the engine's action-speed comparison. Prints the full-belief
outputs too.

    MEM_CAP_GB=6 bash scripts/memguard.sh env PYTHONPATH=. uv run python scripts/agent/check_tools.py --n 10
"""
import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from vgcjax.agent import belief as BL
from vgcjax.agent import calc as CA
from vgcjax.agent import tools as TL
from vgcjax.battle import common as C
from vgcjax.battle.util import mget
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex
from vgcjax.data import ids
from scripts.agent.check_calc import rand_sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--priors", default="data/priors/set_priors_bo1.npz")
    a = ap.parse_args()
    pri_np = np.load(a.priors)
    pri = BL.load_priors(a.priors)
    dex = load_dex("impl")
    cfg = EngineConfig(stage="impl", events=False)
    rng = np.random.default_rng(a.seed)
    species = [s for s in range(len(ids.SPECIES)) if pri_np["skel_n"][s] >= 2]

    def set_of(s, k):
        return dict(species=s, item=int(pri_np["skel_item"][s, k]), ability=int(pri_np["skel_ability"][s, k]),
                    nature=int(pri_np["skel_nature"][s, k]), gender=0, moves=pri_np["skel_moves"][s, k].astype(np.int64),
                    sp=rand_sp(rng))

    def collapse(b, k, sp):
        lw = jnp.full(b.logw.shape[1], -jnp.inf).at[k].set(0.0)
        oh = jax.nn.one_hot(jnp.asarray(sp), BL.NSP)
        return b.replace(logw=b.logw.at[0].set(lw), sp=b.sp.at[0].set(oh))

    @jax.jit
    def run(team, b, mv_out, mv_in):
        st = CA.duel_state(dex, team)
        out = TL.damage_calc(st, b, pri, dex, cfg, CA.ATK, CA.DEF, 0, mv_out, "out")
        inn = TL.damage_calc(st, b, pri, dex, cfg, CA.ATK, CA.DEF, 0, mv_in, "in")
        sp = TL.speed_sieve(st, b, pri, dex, 0, CA.DEF, CA.ATK)
        v_out, _ = CA.damage_rolls(st, dex, cfg, mv_out, False, u=CA.ATK, t=CA.DEF)
        v_in, _ = CA.damage_rolls(st, dex, cfg, mv_in, False, u=CA.DEF, t=CA.ATK)
        truth = dict(out=v_out, inn=v_in, mx_opp=mget(st.mons.maxhp, CA.DEF), mx_us=mget(st.mons.maxhp, CA.ATK),
                     spd=(C.action_speed(st, dex, CA.DEF), C.action_speed(st, dex, CA.ATK)))
        return out, inn, sp, truth

    @jax.jit
    def threats(team, b):
        st = CA.duel_state(dex, team)
        return TL.opp_threats(st, b, pri, dex, cfg, 0, CA.DEF, CA.ATK, crit_p=1 / 24)

    res = dict(cases=0, out_exact=0, in_exact=0, speed_exact=0)
    for _ in range(a.n):
        su, so = int(rng.choice(species)), int(rng.choice(species))
        k = int(rng.integers(0, pri_np["skel_n"][so]))
        us, opp = set_of(su, 0), set_of(so, k)
        dm = lambda x: [m for m in x["moves"] if m > 0 and dex.move_bp[m] > 0]  # noqa: E731
        if not dm(us) or not dm(opp):
            continue
        mo, mi = int(rng.choice(dm(us))), int(rng.choice(dm(opp)))
        team = CA.team_arrays(us, opp)
        b0 = BL.init(pri, jnp.asarray([so] * 6))
        bc = collapse(b0, k, opp["sp"])
        out, inn, sp, t = run(team, bc, jnp.asarray(mo), jnp.asarray(mi))
        vo, vi = np.asarray(t["out"]), np.asarray(t["inn"])
        exp_out = [100 * vo.min() / int(t["mx_opp"]), 100 * vo.max() / int(t["mx_opp"]), float(np.mean(vo >= int(t["mx_opp"])))]
        exp_in = [100 * vi.min() / int(t["mx_us"]), 100 * vi.max() / int(t["mx_us"]), float(np.mean(vi >= int(t["mx_us"])))]
        got_out, got_in = np.asarray(out)[[0, 2, 3]], np.asarray(inn)[[0, 2, 3]]
        so_, su_ = int(t["spd"][0]), int(t["spd"][1])
        exp_sp = (so_ > su_) + 0.5 * (so_ == su_)
        res["cases"] += 1
        res["out_exact"] += bool(np.allclose(got_out, exp_out, atol=1e-4))
        res["in_exact"] += bool(np.allclose(got_in, exp_in, atol=1e-4))
        res["speed_exact"] += bool(abs(float(sp["current"][0]) - exp_sp) < 1e-5)
        full_out, full_in, full_sp, _ = run(team, b0, jnp.asarray(mo), jnp.asarray(mi))
        print(f"{ids.SPECIES[su]} {ids.MOVES[mo]} -> {ids.SPECIES[so]}: collapsed {np.round(got_out, 2)} vs "
              f"{np.round(exp_out, 2)}; prior belief {np.round(np.asarray(full_out), 2)} | {ids.SPECIES[so]} "
              f"{ids.MOVES[mi]} -> us: collapsed {np.round(got_in, 2)} vs {np.round(exp_in, 2)}; prior "
              f"{np.round(np.asarray(full_in), 2)} | speed {({kk: np.round(np.asarray(v), 3).tolist() for kk, v in full_sp.items()})}",
              flush=True)
    th = threats(team, b0)
    print("opp_threats (last case):", {kk: np.round(np.asarray(v), 2).tolist()[:3] for kk, v in th.items()})
    sp = {kk: np.round(np.asarray(v), 3).tolist() for kk, v in TL.stat_prior(pri, so).items() if kk == "skel_p"}
    print("stat_prior skel_p:", sp)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
