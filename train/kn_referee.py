"""Referee for the policy's knowledge features (train/knowledge.py): the engine's exact damage on the true board.

The knowledge features are an approximate float calc over the observation and the Bo1 belief. This module measures
how far they are from the engine (vgcjax/agent/fastcalc.py: the engine's own event chain + formula, i.e. PS's
getDamage) and splits the gap in two:

  formula error  knowledge with the TRUE opponent sets as a single certain skeleton (p = 1) vs the engine: what the
                 approximate calc itself gets wrong
  belief error   knowledge with the real belief vs knowledge with the true sets: what the policy cannot know (the
                 opponent's hidden items / spreads / abilities / moves); the engine would not remove it either
  total          knowledge with the real belief vs the engine

Per state and observer p, two groups of calcs (mean of the 16 rolls, no crit, as a fraction of the target's current
HP, clipped at 2 like the features):
  out   p's active slot i, move j into foe slot k: 16 calcs vs knowledge move[i, j, k, 0] (KO: move[..., 1], immune:
        move[..., 2])
  in    foe slot k's best true move into p's active slot i: 16 calcs, max over moves, vs knowledge own[b, 3k]
        (b = the active's brought index; KO: own[b, 3k + 1])
Only damaging moves of present, alive actives count. Pairs where the engine produces no damage number for a reason
other than type immunity (a failing move) or the target's ability absorbs the move (TryHit, before getDamage: the
damage path has no flag for it) are reported as their own rates and kept out of the damage / immunity scores. Metrics: median / p90 absolute error (fraction of current HP),
relative error where the engine deals >= 5 % (median / p90 / fraction within 5 % and 10 %), KO agreement (P(KO) >= 0.5
on both sides), immunity agreement.

    referee(states, obs, bel, cfg, dex)   batched over a leading dim; obs / bel: one observer's Obs / BeliefObs
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from train import belief_obs as BO
from train import knowledge as KN
from vgcjax.data import ids

I32, F32 = jnp.int32, jnp.float32
_id = lambda tab, n: tab.index(n) if n in tab else -1                              # noqa: E731
_MV_GRASSYGLIDE = _id(ids.MOVES, "grassyglide")
_AB_ARMORTAIL, _AB_QUEENLY, _AB_ILLUSION = (_id(ids.ABILITIES, n) for n in ("armortail", "queenlymajesty", "illusion"))


def true_belief(st, p):
    """BeliefObs holding the opponent's TRUE sets as one certain skeleton per sheet slot."""
    o = 1 - jnp.asarray(p, I32)
    t = st.team
    one = jnp.ones((6, 1), F32)
    return BO.BeliefObs(p=one, item=t.item[o][:, None].astype(jnp.int16), ability=t.ability[o][:, None].astype(jnp.int16),
                        nature=t.nature[o][:, None].astype(jnp.int16), moves=t.moves[o][:, None, :].astype(jnp.int16),
                        sp_mean=t.sp[o].astype(F32) / 32.0, sp_std=jnp.zeros((6, 6), F32),
                        flags=jnp.zeros((6, 3), F32))


def _damaging(mv):
    tab = KN._T
    mv = jnp.clip(mv, 0, KN.N_MOVES - 1)
    cat = jnp.asarray(tab["move_category"], I32)[mv]
    return (mv > 0) & (cat != ids.CAT_STATUS)


def engine_calcs(st, p, cfg, dex):
    """(out [2 i, 4 j, 2 k] (frac, P(KO), type immune, valid, failed, ability absorb), inn [2 i, 2 k] (best frac, best P(KO), valid)) on the
    true board st for observer p."""
    from vgcjax.agent import fastcalc as FC
    from vgcjax.battle import results as RS
    p = jnp.asarray(p, I32)
    o = 1 - p
    m, sd = st.mons, st.sides
    act = sd.active.astype(I32)                                                    # [2 sides, 2 slots]

    def alive(s, k):
        b = act[s, k]
        bc = jnp.clip(b, 0, 3)
        return (b >= 0) & ~m.fainted[s, bc] & (m.hp[s, bc] > 0)
    n_alive = [sum(alive(s, k).astype(I32) for k in range(2)) for s in range(2)]
    tgt = jnp.asarray(KN.TARGET)

    def one(s, i, j, k):
        """side s's slot i move j into the other side's slot k."""
        so = 1 - s
        b, bt = jnp.clip(act[s, i], 0, 3), jnp.clip(act[so, k], 0, 3)
        mv = m.move_ids[s, b, j].astype(I32)
        tg = tgt[jnp.clip(mv, 0, KN.N_MOVES - 1)]
        ally = alive(s, 1 - i).astype(I32)
        ntg = jnp.where(tg == ids.TARGET_ALLADJACENT, n_alive_arr[so] + ally, n_alive_arr[so])
        spread = jnp.isin(tg, jnp.asarray(KN.SPREAD_TARGETS)) & (ntg > 1)
        P = FC.parts(st, dex, cfg, mv, False, s * 4 + b, so * 4 + bt, spread)
        dmg, tag = FC.rolls(dex, cfg, mv, P)
        hp = jnp.maximum(m.hp[so, bt].astype(F32), 1.0)
        valid = alive(s, i) & alive(so, k) & _damaging(mv)
        # PS's type immunity inside getDamage (runImmunity: type chart, ungrounded vs Ground, Scrappy / ignoreImmunity;
        # move_pipeline.damage_parts immune_t): rolls_damage & ~reach
        imm = P["rolls_damage"] & ~P["reach"]
        fail = (tag != RS.NUM) & ~imm                      # no damage number for another reason (fails / no formula)
        # ability absorbs (Flash Fire, Volt Absorb, Levitate-like ...) act at TryHit, before getDamage: the damage path
        # has no flag for them, so these pairs are counted apart (and kept out of the damage / immunity scores)
        ab_t = m.ability[so, bt].astype(I32)
        absorb = jnp.asarray(KN.AB_IMMUNE_TYPE)[jnp.clip(ab_t, 0, KN.N_AB - 1)] == P["mtype"].astype(I32)
        ab_absorb = absorb
        # priority blocks, also before getDamage (PS: Psychic Terrain onTryHit for a grounded target; Armor Tail /
        # Queenly Majesty onFoeTryMove for the holder's side): the calc reads them as immune, the damage path cannot
        terrain = st.field.terrain.astype(I32)
        prio = (jnp.asarray(KN._T["move_priority"], I32)[jnp.clip(mv, 0, KN.N_MOVES - 1)] > 0) | (
            (mv == _MV_GRASSYGLIDE) & (terrain == ids.COND_GRASSYTERRAIN))
        side_ab = jnp.stack([m.ability[so, jnp.clip(act[so, q], 0, 3)].astype(I32) for q in range(2)])
        side_alive = jnp.stack([alive(so, q) for q in range(2)])
        guard = jnp.any(side_alive & ((side_ab == _AB_ARMORTAIL) | (side_ab == _AB_QUEENLY)))
        block = prio & (guard | ((terrain == ids.COND_PSYCHICTERRAIN) & P["grounded"]))
        # Illusion: the observer sees the disguise's species and types (hidden information, not a calc error)
        absorb = absorb | block | (ab_t == _AB_ILLUSION)
        d = jnp.where(imm | fail, 0.0, dmg.astype(F32))
        return jnp.stack([jnp.clip(d.mean() / hp, 0.0, 2.0), jnp.mean(d >= hp), imm.astype(F32), valid.astype(F32),
                          fail.astype(F32), absorb.astype(F32), ab_absorb.astype(F32)])
    n_alive_arr = jnp.stack(n_alive)
    S, I, J, K = [], [], [], []
    for side in (0, 1):                        # 0: observer's moves out, 1: the foe's moves in
        for i in range(2):
            for j in range(4):
                for k in range(2):
                    S.append(side), I.append(i), J.append(j), K.append(k)
    S, I, J, K = (jnp.asarray(x, I32) for x in (S, I, J, K))
    side = jnp.where(S == 0, p, o)
    r = jax.vmap(one)(side, I, J, K)                                               # [32, 7]
    out = r[:16].reshape(2, 4, 2, 7)
    inn = r[16:].reshape(2, 4, 2, 7)                                               # [foe slot i, move j, my slot k]
    v = (inn[..., 3] > 0) & (inn[..., 4] == 0) & (inn[..., 5] == 0)
    best = jnp.where(v, inn[..., 0], -1.0).max(1)                                  # [foe i, my k]
    ko = jnp.where(v, inn[..., 1], 0.0).max(1)
    inn = jnp.stack([best.T, ko.T, v.any(1).T.astype(F32)], -1)                    # [my k, foe i, 3]
    return out, inn


def compare(st, obs, bel, p, cfg, dex):
    """Per-pair values for one state / observer: dict of [2,4,2] (out) and [2,2] (in) arrays."""
    out, inn = engine_calcs(st, p, cfg, dex)
    kb = KN.knowledge(obs, bel)
    kt = KN.knowledge(obs, true_belief(st, p))
    act = st.sides.active.astype(I32)[jnp.asarray(p, I32)]
    b = jnp.clip(act, 0, 3)                                                        # own brought index per slot
    kin = lambda kn: jnp.stack([kn.own[b, 0], kn.own[b, 3]], -1)                   # noqa: E731  [my slot, foe slot]
    kin_ko = lambda kn: jnp.stack([kn.own[b, 1], kn.own[b, 4]], -1)                # noqa: E731
    clean = (out[..., 3] > 0) & (out[..., 4] == 0) & (out[..., 5] == 0)
    return dict(eng_out=out[..., 0], eng_out_ko=out[..., 1], eng_out_imm=out[..., 2],
                out_valid=clean.astype(F32), out_damaging=out[..., 3], out_fail=out[..., 4] * out[..., 3],
                out_absorb=out[..., 5] * out[..., 3], out_ab_absorb=out[..., 6] * out[..., 3],
                kt_out=kt.move[:, :, :2, 0], kb_out=kb.move[:, :, :2, 0], kt_out_ko=kt.move[:, :, :2, 1],
                kb_out_ko=kb.move[:, :, :2, 1], kt_out_imm=kt.move[:, :, :2, 2],
                eng_in=jnp.maximum(inn[..., 0], 0.0), eng_in_ko=inn[..., 1], in_valid=inn[..., 2],
                kt_in=kin(kt), kb_in=kin(kb), kt_in_ko=kin_ko(kt), kb_in_ko=kin_ko(kb))


def referee_raw(states, obs, bel, p, cfg, dex):
    """compare() over a batch (leading dim) for observer p (scalar or [B])."""
    p = jnp.broadcast_to(jnp.asarray(p, I32), jax.tree_util.tree_leaves(states)[0].shape[:1])
    return jax.vmap(lambda s, o, b, pp: compare(s, o, b, pp, cfg, dex))(states, obs, bel, p)


def _err(a, b, valid):
    a, b, v = (np.asarray(x, np.float64).reshape(-1) for x in (a, b, valid))
    v = v > 0.5
    if not v.any():
        return {}
    a, b = a[v], b[v]
    ab = np.abs(a - b)
    big = b >= 0.05
    rel = ab[big] / b[big]
    out = dict(n=int(v.sum()), abs_med=float(np.median(ab)), abs_p90=float(np.quantile(ab, 0.9)))
    if big.any():
        out.update(rel_med=float(np.median(rel)), rel_p90=float(np.quantile(rel, 0.9)),
                   within5=float(np.mean(rel <= 0.05)), within10=float(np.mean(rel <= 0.10)))
    return out


def summarize(raw) -> dict:
    """Metrics from referee_raw output (host numpy)."""
    r = {k: np.asarray(v) for k, v in raw.items()}
    vo, vi = r["out_valid"], r["in_valid"]
    res = {"formula_out": _err(r["kt_out"], r["eng_out"], vo), "belief_out": _err(r["kb_out"], r["kt_out"], vo),
           "total_out": _err(r["kb_out"], r["eng_out"], vo), "formula_in": _err(r["kt_in"], r["eng_in"], vi),
           "belief_in": _err(r["kb_in"], r["kt_in"], vi), "total_in": _err(r["kb_in"], r["eng_in"], vi)}
    agree = lambda a, b, v: float(np.mean(((a >= 0.5) == (b >= 0.5))[v > 0.5])) if (v > 0.5).any() else None  # noqa
    res["ko_agree"] = dict(formula_out=agree(r["kt_out_ko"], r["eng_out_ko"], vo),
                           total_out=agree(r["kb_out_ko"], r["eng_out_ko"], vo),
                           formula_in=agree(r["kt_in_ko"], r["eng_in_ko"], vi),
                           total_in=agree(r["kb_in_ko"], r["eng_in_ko"], vi))
    # type immunity: the calc's flag vs PS's runImmunity flag from the engine's damage path, on the clean pairs
    res["immune_agree_out"] = agree(r["kt_out_imm"], r["eng_out_imm"], vo)
    nd = max(float(r["out_damaging"].sum()), 1.0)
    res["out_fail_rate"] = float(r["out_fail"].sum()) / nd           # moves with no damage number (not immunity)
    res["out_blocked_rate"] = float(r["out_absorb"].sum()) / nd      # stopped before getDamage / Illusion targets
    ab = r["out_ab_absorb"] > 0.5                                    # ability absorbs (Flash Fire, Volt Absorb ...)
    res["absorb_flagged_by_calc"] = float(np.mean(r["kt_out_imm"][ab] > 0.5)) if ab.any() else None
    return res


def flat_metrics(res: dict) -> dict:
    """kn/err_* scalars for the training log."""
    out = {}
    for k, v in res.items():
        if isinstance(v, dict):
            for kk, x in v.items():
                if x is not None and kk != "n":
                    out[f"kn/err_{k}_{kk}"] = x
        elif v is not None:
            out[f"kn/err_{k}"] = v
    return out


def referee(states, obs, bel, p, cfg, dex) -> dict:
    return summarize(jax.device_get(referee_raw(states, obs, bel, p, cfg, dex)))


_JIT = {}


def from_carry(carry, cfg, dex, n=256) -> dict:
    """The training hook: the first n envs of a RealEnv rollout carry (BEnvState + BObs), both observers."""
    es, ob = carry.env_state, carry.out.obs
    if not isinstance(ob, BO.BObs):
        return {}
    take = lambda x: x[:n]                                                         # noqa: E731
    st = jax.tree_util.tree_map(take, es.env.state)
    key = id(cfg), id(dex)
    if key not in _JIT:
        _JIT[key] = jax.jit(lambda s, o, b, p: referee_raw(s, o, b, p, cfg, dex))
    raws = []
    for p in (0, 1):
        o = jax.tree_util.tree_map(lambda x: take(x)[:, p], ob.obs)
        b = jax.tree_util.tree_map(lambda x: take(x)[:, p], ob.bel)
        raws.append(jax.device_get(_JIT[key](st, o, b, jnp.asarray(p, I32))))
    raw = {k: np.concatenate([r[k] for r in raws]) for k in raws[0]}
    return flat_metrics(summarize(raw))
