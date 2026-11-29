"""Check the fast grid calculator (vgcjax/agent/fastcalc.py) against the engine calculator (calc.damage_rolls).

Random cases: attacker / defender from the Bo1 set priors (any skeleton, start-of-battle abilities included: the duel
has no switch-in), random SP, a move from the attacker's skeleton (or, 30%, any damaging move in the dex), crit 25%,
and board variety set directly on the duel state: weather, terrain, offensive / defensive boosts, burn, the
defender's HP fraction, Reflect / Light Screen. Per case a grid of G random spreads for BOTH mons (HP fraction kept,
as belief._hyp_state does): fastcalc.parts once on the reference board, fastcalc.rolls per grid point, versus
calc.damage_rolls on each grid board. Grid points flagged by needs_slow (both HPs and speeds vary here) are counted separately
(the callers use the slow path there); the rest must agree on all 16 rolls and the result tag.

Also re-audits the effect registry: every damage-hook handler whose source reads hp / maxhp / stats must be in
fastcalc.AUDITED_HP_EFFECTS.

    MEM_CAP_GB=6 bash scripts/memguard.sh env PYTHONPATH=. uv run python scripts/agent/check_fastcalc.py --n 200
"""
import argparse
import inspect
import json
import re
import time

import jax
import jax.numpy as jnp
import numpy as np

from vgcjax.agent import calc as CA
from vgcjax.agent import fastcalc as FC
from vgcjax.battle.util import mget, mset
from vgcjax.config import EngineConfig
from vgcjax.core import stats as ST
from vgcjax.core.dex import load_dex
from vgcjax.data import ids
from vgcjax.effects import conditions as CO
from vgcjax.effects import modifiers as MOD
from scripts.agent.check_calc import rand_sp

I32 = jnp.int32
HOOKS = ("BasePower", "ModifyAtk", "ModifySpA", "ModifyDef", "ModifySpD", "ModifySTAB", "ModifyDamage",
         "ModifyCritRatio")


def audit():
    """Damage-hook handlers reading hp / maxhp / stats that fastcalc does not know about."""
    bad = []
    for hook in HOOKS:
        for md in MOD.MODS.get(hook, []):
            try:
                src = inspect.getsource(md.fn)
            except (OSError, TypeError):
                src = ""
            if re.search(r"\.(hp|maxhp|stats)\b", src):
                e = md.effect
                name = None
                for base, tab in ((ids.ABILITY_BASE, ids.ABILITIES), (ids.ITEM_BASE, ids.ITEMS),
                                  (ids.MOVE_BASE, ids.MOVES)):
                    if base <= e < base + len(tab) - 1:
                        name = tab[e - base + 1]
                if name not in FC.AUDITED_HP_EFFECTS:
                    bad.append((hook, name or e))
    return bad


def set_spread(st, dex, ref, sp6, nature):
    """Stats / maxhp for a spread with the HP fraction kept (belief._hyp_state's rule)."""
    m = st.mons
    num, den = mget(m.hp, ref).astype(I32), jnp.maximum(mget(m.maxhp, ref).astype(I32), 1)
    maxhp, stats = ST.calc_stats(dex.species_base_stats[mget(m.species, ref).astype(I32)], sp6,
                                 dex.nature_plus[nature], dex.nature_minus[nature])
    hp = jnp.maximum((maxhp * num + den - 1) // den, jnp.where(num > 0, 1, 0))
    return st.replace(mons=m.replace(stats=mset(m.stats, ref, stats.astype(m.stats.dtype), True),
                                     maxhp=mset(m.maxhp, ref, jnp.asarray(maxhp, m.maxhp.dtype), True),
                                     hp=mset(m.hp, ref, jnp.asarray(hp, m.hp.dtype), True))), stats, maxhp


def board(st, weather, terrain, bu, bt, burn, hp_num, screens):
    """Weather / terrain (5 turns), boosts of attacker / defender, burn on the attacker, defender hp = maxhp *
    hp_num / 100 (>= 1), side conditions bits on the defender's side."""
    f = st.field
    f = f.replace(weather=jnp.asarray(weather, f.weather.dtype),
                  weather_state=f.weather_state.at[0].set(jnp.where(weather > 0, 5, 0).astype(f.weather_state.dtype)),
                  terrain=jnp.asarray(terrain, f.terrain.dtype),
                  terrain_state=f.terrain_state.at[0].set(jnp.where(terrain > 0, 5, 0).astype(f.terrain_state.dtype)))
    m = st.mons
    boosts = mset(mset(m.boosts, CA.ATK, bu.astype(m.boosts.dtype), True), CA.DEF, bt.astype(m.boosts.dtype), True)
    status = mset(m.status, CA.ATK, jnp.where(burn, CO.cid("brn"), mget(m.status, CA.ATK)).astype(m.status.dtype),
                  True)
    mx = mget(m.maxhp, CA.DEF).astype(I32)
    hp = mset(m.hp, CA.DEF, jnp.maximum(mx * hp_num // 100, 1).astype(m.hp.dtype), True)
    sd = st.sides
    sd = sd.replace(side_cond_bits=sd.side_cond_bits.at[1].set(sd.side_cond_bits[1] | screens.astype(jnp.uint32)))
    return st.replace(field=f, mons=m.replace(boosts=boosts, status=status, hp=hp), sides=sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--priors", default="data/priors/set_priors_bo1.npz")
    a = ap.parse_args()
    bad_audit = audit()
    print("audit: unlisted hp/stat-reading handlers:", bad_audit, flush=True)
    pri = np.load(a.priors)
    dex = load_dex("impl")
    cfg = EngineConfig(stage="impl", events=False)
    rng = np.random.default_rng(a.seed)
    species = [s for s in range(len(ids.SPECIES)) if pri["skel_n"][s] > 0]
    all_dmg = [m for m in range(1, len(ids.MOVES)) if int(dex.move_bp[m]) > 0 or int(dex.move_ohko[m]) > 0
               or int(dex.move_fixed_damage[m]) != 0]
    extra = [ids.MOVES.index(n) for n in ("eruption", "hardpress", "superfang", "foulplay", "bodypress", "psyshock",
                                          "gyroball", "reversal", "endeavor", "finalgambit", "sheercold", "nightshade",
                                          "weatherball", "knockoff", "facade", "hex", "heavyslam", "lowkick",
                                          "terrainpulse", "expandingforce", "solarbeam", "risingvoltage")
             if n in ids.MOVES]
    weathers = [0] * 3 + [CO.cid(w) for w in ("raindance", "sunnyday", "sandstorm", "snowscape") if w in ids.CONDITIONS]
    terrains = [0] * 3 + [CO.cid(w) for w in ("electricterrain", "grassyterrain", "psychicterrain", "mistyterrain")
                          if w in ids.CONDITIONS]
    scr_bits = [1 << (CO.cid(w) - ids.SIDE_BASE) for w in ("reflect", "lightscreen", "auroraveil")
                if w in ids.CONDITIONS]

    def sample_set(s):
        k = int(rng.integers(0, pri["skel_n"][s]))
        return dict(species=s, item=int(pri["skel_item"][s, k]), ability=int(pri["skel_ability"][s, k]),
                    nature=int(pri["skel_nature"][s, k]), gender=0, moves=pri["skel_moves"][s, k].astype(np.int64),
                    sp=rand_sp(rng))

    @jax.jit
    def case(team, move, crit, bmods, sp_u, sp_t):
        st = board(CA.duel_state(dex, team), *bmods)
        nu, nt = mget(st.mons.nature, CA.ATK).astype(I32), mget(st.mons.nature, CA.DEF).astype(I32)
        P = FC.parts(st, dex, cfg, move, crit)
        flag = FC.needs_slow(st, dex, move, P, vary_user_hp=True, vary_target_hp=True, vary_spe=True)

        def point(su, stt):
            s1, us5, _ = set_spread(st, dex, CA.ATK, su, nu)
            s2, ts5, tmx = set_spread(s1, dex, CA.DEF, stt, nt)
            fv, ft = FC.rolls(dex, cfg, move, P, us5, ts5, tmx)
            sv, stg = CA.damage_rolls(s2, dex, cfg, move, crit)
            return fv, ft, sv, stg
        fv, ft, sv, stg = jax.vmap(point)(sp_u, sp_t)
        return fv, ft, sv, stg, flag

    res = dict(cases=0, points=0, flagged_points=0, agree_unflagged=0, mismatch_unflagged=0, flagged_would_differ=0)
    t0 = time.time()
    shown = 0
    while res["cases"] < a.n:
        A_, D_ = sample_set(int(rng.choice(species))), sample_set(int(rng.choice(species)))
        mvs = [m for m in A_["moves"] if m > 0 and (dex.move_bp[m] > 0 or dex.move_ohko[m] > 0
                                                     or dex.move_fixed_damage[m] != 0)]
        r = rng.random()
        if r < 0.15 and extra:
            move = int(rng.choice(extra))
        elif r < 0.3 or not mvs:
            move = int(rng.choice(all_dmg))
        else:
            move = int(rng.choice(mvs))
        crit = bool(rng.random() < 0.25)
        bu = np.zeros(7, np.int64)
        bt = np.zeros(7, np.int64)
        if rng.random() < 0.4:
            bu[rng.integers(0, 5)] = rng.integers(-2, 3)
            bt[rng.integers(0, 5)] = rng.integers(-2, 3)
        scr = int(rng.choice(scr_bits)) if (scr_bits and rng.random() < 0.15) else 0
        bm = (jnp.asarray(int(rng.choice(weathers))), jnp.asarray(int(rng.choice(terrains))), jnp.asarray(bu),
              jnp.asarray(bt), jnp.asarray(rng.random() < 0.15), jnp.asarray(int(rng.choice([100, 100, 75, 40, 20]))),
              jnp.asarray(scr))
        spu = jnp.asarray(np.stack([rand_sp(rng) for _ in range(a.grid)]))
        spt = jnp.asarray(np.stack([rand_sp(rng) for _ in range(a.grid)]))
        fv, ft, sv, stg, flag = case(CA.team_arrays(A_, D_), jnp.asarray(move), jnp.asarray(crit), bm, spu, spt)
        fv, sv = np.asarray(fv), np.asarray(sv)
        same = np.all(fv == sv, axis=1) & (np.asarray(ft) == np.asarray(stg))
        res["cases"] += 1
        res["points"] += a.grid
        if bool(flag):
            res["flagged_points"] += a.grid
            res["flagged_would_differ"] += int((~same).sum())
        else:
            res["agree_unflagged"] += int(same.sum())
            res["mismatch_unflagged"] += int((~same).sum())
            if (~same).any() and shown < 15:
                shown += 1
                i = int(np.argmax(~same))
                print(f"MISMATCH {ids.SPECIES[A_['species']]}({ids.ITEMS[A_['item']]},{ids.ABILITIES[A_['ability']]}) "
                      f"{ids.MOVES[move]} crit={crit} -> {ids.SPECIES[D_['species']]}({ids.ITEMS[D_['item']]},"
                      f"{ids.ABILITIES[D_['ability']]}) board={[np.asarray(x).tolist() for x in bm]}: "
                      f"fast {fv[i][:4]} slow {sv[i][:4]}", flush=True)
        if res["cases"] == 1:
            print(f"first case (compile) {time.time() - t0:.1f}s", flush=True)
    res["audit_unlisted"] = len(bad_audit)
    u = res["agree_unflagged"] + res["mismatch_unflagged"]
    res["agreement_rate_unflagged"] = res["agree_unflagged"] / max(u, 1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
