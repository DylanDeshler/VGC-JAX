"""Fast exact damage over stat grids: the engine's event chain once per hypothesis, the formula arithmetically.

calc.damage_rolls runs the whole getDamage (battle/move_pipeline.py) per grid point and roll. Almost all of that cost
is the event chain (basePowerCallback, the BasePower / ModifyAtk / ModifyDef / ModifySTAB / ModifyDamage runEvent
folds, weather, crit, type effectiveness), and almost none of it depends on the SP-derived stats. So:

  parts(st, ...)     runs move_pipeline.damage_parts ONCE on a reference board (the hypothesis' item / ability /
                     nature / field / boosts / status; any stat values) with the CRIT draw forced like calc.py, and
                     keeps the per-target formula inputs: bp after BasePower, the ModifyAtk/SpA and ModifyDef/SpD
                     event modifiers (4096-scale, already chained in PS handler order with chainModify rounding),
                     whether Hustle's relay replacement fired, STAB after ModifySTAB, the weather modifier, the
                     ModifyDamage modifier, effectiveness, crit, burn / spread / Parental Bond / Piercing Drill flags,
                     fixed damage, Unaware zeroing.
  rolls(P, stats)    re-runs only the arithmetic for other stat values, exactly as getDamage does it:
                       attack  = raw_stats(stats, boosts, crit, Unaware)          (PS :1725-1760; damage.raw_stats)
                       attack  = modify(hustle ? modify(attack, 3/2) : attack, atk_m4096)
                                 (runEvent('ModifyAtk'): relay replacements, then finalModify with event.modifier;
                                  effects/modifiers.run)
                       defense = modify(defense, def_m4096)                         (runEvent('ModifyDef'/'ModifySpD'))
                       damage.get_damage_core(..., atk_post, def_post, bp_post, stab_post, final, weather, roll 0..15)
                     i.e. the identical formula code (base damage, spread, weather, crit, roll, STAB, type, burn,
                     final modifier, Piercing Drill, 16-bit truncation, OHKO = target maxhp).

Exactness. rolls(P, stats) == calc.damage_rolls on the board with those stats iff P does not depend on them. The
event chain reads stats / HP in a few places only (audited: every BasePower / ModifyAtk / ModifySpA / ModifyDef /
ModifySpD / ModifySTAB / ModifyDamage / ModifyCritRatio handler, move_callbacks.base_power / fixed_damage;
scripts/agent/check_fastcalc.py re-audits the handler sources):
  user HP      Eruption / Water Spout, Reversal / Flail, Final Gambit, Endeavor; Blaze / Torrent / Overgrow / Swarm
  target HP    Hard Press, Super Fang, Endeavor; Multiscale
  speed        Gyro Ball (getStat('spe')); handler sort keys use the stored mons.speed, which no grid changes
needs_slow() flags these (given which HPs the caller varies) and also self-checks P at the reference stats (the
re-applied ModifyAtk / ModifyDef must reproduce the engine's values: an unknown relay replacement is caught there);
callers then use calc.damage_rolls (or, for target-HP dependence, parts per HP value: see belief.damage_dealt_fast).
Everything else (items, abilities, field, screens, boosts, burn, crit, Foul Play / Body Press / Psyshock stat
overrides, OHKO) is exact by construction.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from vgcjax.agent import calc as CA
from vgcjax.battle import damage as D
from vgcjax.battle import move_pipeline as MP
from vgcjax.battle import results as RS
from vgcjax.battle.util import mget
from vgcjax.core import fixedpoint as fp
from vgcjax.core import rng as R
from vgcjax.data import ids

I32 = jnp.int32


def _ids(table, names, prefix):
    out = []
    for n in names:
        if n in table:
            out.append(table.index(n))
    return tuple(out) if out else (-1,)


_M = lambda *n: _ids(ids.MOVES, n, "MOVE")          # noqa: E731
_A = lambda *n: _ids(ids.ABILITIES, n, "ABILITY")   # noqa: E731
USER_HP_MOVES = _M("eruption", "waterspout", "dragonenergy", "reversal", "flail", "finalgambit", "endeavor")
TARGET_HP_MOVES = _M("hardpress", "crushgrip", "wringout", "brine", "superfang", "ruination", "naturesmadness",
                     "endeavor")
SPEED_MOVES = _M("gyroball", "electroball")
USER_HP_ABILITIES = _A("blaze", "torrent", "overgrow", "swarm", "defeatist")
TARGET_HP_ABILITIES = _A("multiscale", "shadowshield")
HUSTLE = _A("hustle")[0]
# the handler effects audited as reading HP / stats (check_fastcalc.py asserts the registry has no others)
AUDITED_HP_EFFECTS = ("blaze", "torrent", "overgrow", "swarm", "multiscale")


def _in(x, vals):
    x = jnp.asarray(x, I32)
    return jnp.any(x[..., None] == jnp.asarray(vals, I32), axis=-1)


def parts(st, dex, cfg, move, crit=False, u=CA.ATK, t=CA.DEF, spread=False):
    """Formula inputs of `move` from u into t on board st (dict of scalars), with the crit draw forced to `crit`
    exactly as calc.damage_rolls does (the damage roll is drawn later, by rolls())."""
    u, t, move = jnp.asarray(u, I32), jnp.asarray(t, I32), jnp.asarray(move, I32)
    targets = jnp.asarray([t, -1, -1], I32)
    on = jnp.asarray([True, False, False])
    rng = R.make_rng(jax.random.PRNGKey(0), st.meta.step_counter, forced=CA._forced(st, u, t, move, 0, crit))
    mt, bp, _ = MP.modified_type_bp(st, dex, u, t, move)
    _, _, P = MP.damage_parts(st, dex, rng, cfg, u, move, targets, jnp.asarray(spread), 1, on, mtype=mt, bp=bp)
    P = jax.tree_util.tree_map(lambda x: x[0] if (hasattr(x, "ndim") and x.ndim >= 1 and x.shape[0] == 3) else x, P)
    P = dict(P)
    P["atk"] = dict(P["atk"])
    # Hustle (effects/ability_mods.hustle_atk): the only relay-replacing ModifyAtk / Def-family handler; it fires
    # when the ModifyAtk runEvent ran (reach, physical) with an active Hustle holder as the user
    P["hustle"] = P["reach"] & (dex.move_category[move] == ids.CAT_PHYSICAL) & (
        mget(st.mons.ability, u).astype(I32) == HUSTLE) & mget(st.mons.is_active, u)
    P["spread"] = jnp.asarray(spread)
    P["u_stats5"], P["t_stats5"], P["t_maxhp"] = mget(st.mons.stats, u), mget(st.mons.stats, t), mget(st.mons.maxhp, t)
    return P


def _post_stats(dex, move, P, atk_stats5, def_stats5):
    """(attack, defense) after the ModifyAtk / ModifyDef-family events for other stored stats."""
    a = P["atk"]
    att, dfn, _, _ = D.raw_stats(dex, move, P["will_crit"], atk_stats5, a["atk_boosts7"], def_stats5, P["boosts_t"],
                                 P["zero_off"], P["zero_def"])
    att = jnp.where(P["hustle"], fp.modify(att, 3, 2), att)
    return fp.modify_raw(att, P["atk_m4096"]), fp.modify_raw(dfn, P["def_m4096"])


def rolls(dex, cfg, move, P, atk_stats5=None, def_stats5=None, def_maxhp=None):
    """(i32[16] damage for rolls 0..15, result tag) like calc.damage_rolls, for the user's stored stats atk_stats5
    (i[5]: atk def spa spd spe), the target's def_stats5 and max HP (None: the reference board's)."""
    move = jnp.asarray(move, I32)
    a = P["atk"]
    atk_stats5 = P["u_stats5"] if atk_stats5 is None else atk_stats5
    def_stats5 = P["t_stats5"] if def_stats5 is None else def_stats5
    def_maxhp = P["t_maxhp"] if def_maxhp is None else def_maxhp
    att, dfn = _post_stats(dex, move, P, jnp.asarray(atk_stats5, I32), jnp.asarray(def_stats5, I32))
    atk = dict(a, atk_stats5=atk_stats5)
    is_struggle = P["is_struggle"]

    def one(r):
        return D.get_damage_core(dex, move, **atk, def_stats5=def_stats5, def_boosts7=P["boosts_t"],
                                 def_types=P["def_types"], def_maxhp=def_maxhp, def_grounded=P["grounded"],
                                 def_crit_immune=P["crit_immune"], crit_draw=P["crit_draw"], roll=r,
                                 spread=P["spread"], pbond_hit2=P["pb2"], canary_crit=cfg.flags.canary_crit_2048,
                                 final_m4096=P["final"], mtype=P["mtype"], bp=P["bp"], fixed=P["fixed"],
                                 weather_m4096=P["wmod"], bp_post=P["bp_post"], atk_post=att, def_post=dfn,
                                 stab_post=jnp.where(is_struggle, 4096, P["stab_post"]), no_burn=P["no_burn"],
                                 ignore_immunity=P["scr"], type_mod=jnp.where(is_struggle, 0, P["eff"]),
                                 bypass_protect=P["pdb"])
    dmg, kind, _ = jax.vmap(one)(jnp.arange(16, dtype=I32))
    k0 = kind[0]
    tag = jnp.where(k0 == D.DMG_NUMBER, RS.NUM, jnp.where(k0 == D.DMG_FALSE, RS.BOOL,
                                                          jnp.where(k0 == D.DMG_UNDEFINED, RS.UNDEF, RS.NUM)))
    return dmg, tag


def hp_dependent(st, u, t, move, vary_user_hp=False, vary_target_hp=False, vary_spe=False):
    """bool: the event chain reads an HP (or speed) the caller varies across its grid (module docstring list)."""
    ab_u = mget(st.mons.ability, u).astype(I32)
    ab_t = mget(st.mons.ability, t).astype(I32)
    dep = jnp.zeros((), bool)
    if vary_user_hp:
        dep = dep | _in(move, USER_HP_MOVES) | _in(ab_u, USER_HP_ABILITIES)
    if vary_target_hp:
        dep = dep | _in(move, TARGET_HP_MOVES) | _in(ab_t, TARGET_HP_ABILITIES)
    if vary_spe:
        dep = dep | _in(move, SPEED_MOVES)
    return dep


def self_check(dex, move, P):
    """bool: re-applying the extracted modifiers to the reference board's own stats reproduces the engine's
    ModifyAtk / ModifyDef results (False: an unmodelled relay replacement; use the slow path)."""
    att, dfn = _post_stats(dex, jnp.asarray(move, I32), P, jnp.asarray(P["u_stats5"], I32),
                           jnp.asarray(P["t_stats5"], I32))
    return ~P["reach"] | ((att == P["att"]) & (dfn == P["dfn"]))


def needs_slow(st, dex, move, P, u=CA.ATK, t=CA.DEF, vary_user_hp=False, vary_target_hp=False, vary_spe=False):
    """bool: rolls(P, ...) may differ from the engine on this grid -> use calc.damage_rolls."""
    return hp_dependent(st, u, t, move, vary_user_hp, vary_target_hp, vary_spe) | ~self_check(dex, move, P)


def damage_rolls(st, dex, cfg, move, crit=False, u=CA.ATK, t=CA.DEF, spread=False):
    """Drop-in for calc.damage_rolls via parts + rolls (no grid: exact whenever self_check holds)."""
    P = parts(st, dex, cfg, move, crit, u, t, spread)
    return rolls(dex, cfg, move, P)
