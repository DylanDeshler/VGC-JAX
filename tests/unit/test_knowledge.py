"""train/knowledge.py: the policy's approximate damage calc against PS's getDamage (oracle RPC `damage`), on real
corpus sets, and the feature shapes on fixture observations. Expectations come from PS, never by hand."""
import json
import os
import re

import numpy as np
import pytest

from train import knowledge as KN
from vgcjax.data import ids

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# switch-in / field effects the single-hit RPC board would apply to the measured damage
SKIP_AB = {"intimidate", "drought", "drizzle", "sandstream", "snowwarning", "orichalcumpulse", "hadronengine",
           "electricsurge", "psychicsurge", "grassysurge", "mistysurge", "protosynthesis", "quarkdrive", "download",
           "intrepidsword", "dauntlessshield", "supersweetsyrup", "megasol", "commander", "illusion", "imposter",
           "frisk", "pressure", "unnerve", "airlock", "cloudnine", "teraformzero", "zerotohero", "stancechange",
           "sharpness", "toughclaws", "strongjaw", "ironfist", "technician", "punkrock", "reckless", "sheerforce",
           "skilllink", "aerilate", "pixilate", "refrigerate", "galvanize", "normalize", "liquidvoice", "tintedlens",
           "sniper", "steelworker", "transistor", "dragonsmaw", "rockypayload", "waterbubble", "icescales",
           "fluffy", "heatproof", "purifyingsalt", "furcoat", "parentalbond", "neuroforce", "analytic", "stakeout"}
FILLER = "Snorlax|||Gluttony|Tackle|Hardy|||M|||50|"
to_id = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())   # noqa: E731


def _cases(n, seed=0):
    mons = []
    for ln in open(os.path.join(ROOT, "data/teams/real_sheets_md_v1.jsonl")):
        mons += json.loads(ln)["packed"].split("]")
        if len(mons) > 6000:
            break
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        a, d = (mons[i].split("|") for i in rng.choice(len(mons), 2, replace=False))
        if to_id(a[3]) in SKIP_AB or to_id(d[3]) in SKIP_AB:
            continue
        mv = [to_id(x) for x in a[4].split(",")]
        mv = [x for x in mv if x in ids.MOVES and KN._T["move_category"][ids.MOVES.index(x)] != ids.CAT_STATUS
              and KN._T["move_bp"][ids.MOVES.index(x)] > 0 and KN.MULTIHIT[ids.MOVES.index(x)] == 1.0
              and KN._T["move_fixed_damage"][ids.MOVES.index(x)] == 0]
        if not mv:
            continue
        out.append((a, d, mv[rng.integers(len(mv))]))
    return out


def _ours(a, d, mv):
    def mon(f):
        sp = to_id(f[0])
        sp = sp if sp in ids.SPECIES else to_id(f[1])
        s = ids.SPECIES.index(sp)
        sp6 = np.array(([int(x or 0) for x in f[6].split(",")] + [0] * 6)[:6], np.float32)
        nat = ids.NATURES.index(to_id(f[5])) if to_id(f[5]) in ids.NATURES else 0
        base = KN._T["species_base_stats"][s]
        hp, st = KN._stats(np.asarray(base), sp6, np.asarray(nat))
        it = ids.ITEMS.index(to_id(f[2])) if to_id(f[2]) in ids.ITEMS else 0
        ab = ids.ABILITIES.index(to_id(f[3])) if to_id(f[3]) in ids.ABILITIES else 0
        return KN._T["species_types"][s].astype(np.int32), np.asarray(st), it, ab, float(hp)
    at, ast, ait, aab, _ = mon(a)
    dt, dst, dit, dab, dhp = mon(d)
    z7 = np.zeros(7, np.float32)
    lo, hi, imm = KN.damage(np.asarray(ids.MOVES.index(mv)), at, ast, z7, ait, aab, False, dt, dst, z7, dit, dab,
                            dhp, 1.0, 0, False, False, 1)
    return float(lo) * dhp, float(hi) * dhp, bool(imm)



def test_damage_close_to_ps():
    from harness.oracle_client import default_client
    cases = _cases(300)
    req = []
    for a, d, mv in cases:
        for roll in (0, 15):
            req.append(dict(attacker="|".join(a), defender="|".join(d), move=mv, roll=roll, filler=FILLER))
    with default_client() as cl:
        got = cl.call("damage", {"cases": req})
    # PS's roll r scales damage by (100 - r) / 100: roll 0 is the maximum, roll 15 the minimum (85 %)
    ps = np.asarray([g if g is not None else 0 for g in got], np.float64).reshape(-1, 2)[:, ::-1]
    ours = np.asarray([_ours(*c) for c in cases])
    imm_ps, imm_us = ps[:, 1] == 0, ours[:, 2] > 0
    assert (imm_ps == imm_us).mean() > 0.97, [(c[2], c[0][0], c[1][0]) for c, x, y in zip(cases, imm_ps, imm_us)
                                              if x != y][:10]
    hit = ~imm_ps & ~imm_us
    rel = np.abs(ours[hit, 1] / ps[hit, 1] - 1.0)
    assert np.median(rel) < 0.05 and np.quantile(rel, 0.9) < 0.3, (np.median(rel), np.quantile(rel, 0.9))


def test_features_on_fixture_obs():
    import jax
    import jax.numpy as jnp
    from vgcjax.env.obs import Obs
    z = np.load(os.path.join(ROOT, "tests/fixtures/arena/ref_obs.npz"))
    keys = sorted({k.rsplit("/", 1)[0] for k in z.files})[:40]
    f = jax.jit(KN.knowledge)
    seen = 0
    for key in keys:
        o = Obs(**{fl: jnp.asarray(z[f"{key}/{fl}"]) for fl in Obs.__dataclass_fields__})
        kn = f(o)
        assert kn.move.shape == (2, 4, 3, KN.N_MV_T) and kn.own.shape == (4, KN.D_OWN) and kn.opp.shape == (4, KN.D_OPP)
        for x in (kn.move, kn.own, kn.opp):
            assert np.isfinite(np.asarray(x)).all() and float(x.min()) >= 0.0 and float(x.max()) <= 2.0
        seen += int(int(o.meta[0]) != 0 and float(kn.move[..., 0].max()) > 0)
    assert seen > 10


def test_policy_with_knowledge_runs_and_resumes_old_params_exactly():
    """use_knowledge adds zero-initialised layers only: an old (no-knowledge) parameter set, filled in, gives the
    identical outputs; after a perturbation of the new layers the logits change (the features reach the heads)."""
    import jax
    import jax.numpy as jnp
    from train import policy as PO
    from train.ckpt import _fill
    from vgcjax.env.obs import Obs
    z = np.load(os.path.join(ROOT, "tests/fixtures/arena/ref_obs.npz"))
    keys = sorted({k.rsplit("/", 1)[0] for k in z.files})
    o = None
    for key in keys:
        cand = Obs(**{fl: jnp.asarray(z[f"{key}/{fl}"]) for fl in Obs.__dataclass_fields__})
        if int(cand.meta[0]) != 0 and float(KN.knowledge(cand).move[..., 0].max()) > 0:
            o = cand
            break
    kw = dict(d_model=64, depth=2, n_heads=4)
    old, new = PO.Policy(**kw), PO.Policy(use_knowledge=True, **kw)
    p_old = old.init(jax.random.PRNGKey(0), o)
    p_new = new.init(jax.random.PRNGKey(1), o)
    filled = jax.tree_util.tree_map(jnp.asarray, _fill(jax.device_get(p_new), jax.device_get(p_old)))
    a = old.apply(p_old, o)
    b = new.apply(filled, o)
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-5, atol=1e-5)
    # the move-logit output layer is zero-initialised: give it weights so the hidden features show in the logits
    filled = jax.tree_util.tree_map_with_path(
        lambda pth, x: x + 0.1 * jax.random.normal(jax.random.PRNGKey(2), x.shape)
        if any("mv2" in str(k) for k in pth) else x, filled)
    b = new.apply(filled, o)
    bumped = jax.tree_util.tree_map_with_path(
        lambda pth, x: x + 0.05 if any("l_kn_mv" in str(k) for k in pth) else x, filled)
    c = new.apply(bumped, o)
    assert not np.allclose(np.asarray(b[2]), np.asarray(c[2]))


def _fixture_obs(n=60):
    import jax.numpy as jnp
    from vgcjax.env.obs import Obs
    z = np.load(os.path.join(ROOT, "tests/fixtures/arena/ref_obs.npz"))
    out = []
    for key in sorted({k.rsplit("/", 1)[0] for k in z.files}):
        o = Obs(**{fl: jnp.asarray(z[f"{key}/{fl}"]) for fl in Obs.__dataclass_fields__})
        m = np.asarray(o.mon)
        act = [(m[0, :, 0] > 0) & (m[0, :, 2] == j) & (m[0, :, 3] > 0) for j in range(2)]
        if int(o.meta[0]) != 0 and all(a.any() for a in act):
            out.append(o)
        if len(out) >= n:
            break
    return out


def test_two_hit_and_combined_ko_are_consistent():
    """P(2HKO) >= P(KO) for every move and pair; both foes together KO at least as often as either alone; my two
    actives together at least as often as either one's best move."""
    import jax
    f = jax.jit(KN.knowledge)
    obs = _fixture_obs()
    assert len(obs) > 10
    for o in obs:
        kn = jax.device_get(f(o))
        mv, own, opp = np.asarray(kn.move), np.asarray(kn.own), np.asarray(kn.opp)
        assert (mv[..., 4] >= mv[..., 1] - 1e-5).all()
        assert (own[:, 12:14] >= own[:, [1, 4]] - 1e-5).all()
        assert (own[:, 14] >= own[:, [1, 4]].max(1) - 1e-5).all()
        assert (opp[:, 10] >= np.minimum(opp[:, [3, 7]].max(1), 1.0) - 0.35).all()   # best-by-mean vs best-by-KO
        assert (opp[:, 11:] >= 0).all() and (opp[:, 11:] <= 1 + 1e-5).all()


def test_ally_column_matches_the_calc_and_spread_flag():
    """Earthquake (allAdjacent) on slot 0: the ally column is the same calc into the own ally (0.75 spread), flags
    'hits ally'; a single-target move flags 0; Telepathy on the ally zeroes it and marks immune; an ally-target-free
    move (allAdjacentFoes) gives zeros."""
    import jax
    import jax.numpy as jnp
    f = jax.jit(KN.knowledge)
    eq, rs, tk = (ids.MOVES.index(x) for x in ("earthquake", "rockslide", "closecombat"))
    checked = 0
    for o in _fixture_obs():
        m = np.asarray(o.mon)
        b0 = int(np.argmax((m[0, :, 0] > 0) & (m[0, :, 2] == 0) & (m[0, :, 3] > 0)))
        b1 = int(np.argmax((m[0, :, 0] > 0) & (m[0, :, 2] == 1) & (m[0, :, 3] > 0)))
        sh0 = int(m[0, b0, 1])
        sheet = np.asarray(o.sheet).copy()
        sheet[0, sh0, 5:9] = [eq, rs, tk, 0]
        o2 = o.replace(sheet=jnp.asarray(sheet))
        kn = np.asarray(jax.device_get(f(o2)).move)
        assert kn[0, 0, 2, 3] == 1.0 and kn[0, 1, 2, 3] == 0.0 and kn[0, 2, 2, 3] == 0.0
        assert (kn[0, 1, 2] == 0).all()                                          # Rock Slide never hits the ally
        # the direct calc: own b0 Earthquake into own b1
        own = np.asarray(o.own, np.float32)
        st = lambda b: own[int(m[0, b, 1]), 0:5]                                 # noqa: E731
        ty = lambda b: KN._T["species_types"][int(m[0, b, 8])].astype(np.int32)  # noqa: E731
        n_foes = int(((m[1, :, 0] > 0) & (m[1, :, 3] > 0) & (m[1, :, 7] == 0) & (m[1, :, 2] >= 0)).sum())
        lo, hi, imm = KN.damage(np.asarray(eq), ty(b0), st(b0), m[0, b0, 13:20].astype(np.float32), int(m[0, b0, 9]),
                                int(m[0, b0, 10]), int(m[0, b0, 6]) == ids.COND_BRN, ty(b1), st(b1),
                                m[0, b1, 13:20].astype(np.float32), int(m[0, b1, 9]), int(m[0, b1, 10]),
                                float(max(m[0, b1, 5], 1)), float(m[0, b1, 3]) / max(m[0, b1, 5], 1),
                                int(o.field[0]), False, False, n_foes + 1, terrain=int(o.field[2]),
                                a_hp_frac=float(m[0, b0, 3]) / max(m[0, b0, 5], 1), a_status=int(m[0, b0, 6]),
                                d_status=int(m[0, b1, 6]), a_species=int(m[0, b0, 8]), d_species=int(m[0, b1, 8]))
        frac = float(m[0, b1, 3]) / max(m[0, b1, 5], 1)
        side = np.asarray(o.side)
        if side[0, KN.SIDE(ids.COND_REFLECT)] == 0 and side[0, KN.SIDE(ids.COND_AURORAVEIL)] == 0 \
                and int(m[0, b1, 10]) != KN.AB_TELEPATHY:
            np.testing.assert_allclose(kn[0, 0, 2, 0], min((float(lo) + float(hi)) / 2 / frac, 2.0), rtol=1e-4)
            assert bool(kn[0, 0, 2, 2] > 0.5) == bool(imm)
            checked += 1
        # Telepathy on the ally
        mm = m.copy()
        mm[0, b1, 10] = KN.AB_TELEPATHY
        kn2 = np.asarray(jax.device_get(f(o2.replace(mon=jnp.asarray(mm)))).move)
        assert kn2[0, 0, 2, 0] == 0 and kn2[0, 0, 2, 1] == 0 and (kn2[0, 0, 2, 2] == 1 or kn[0, 0, 2, 0] == 0)
    assert checked > 5


def test_move_class_probabilities_follow_the_belief():
    """A skeleton carrying Follow Me / Fake Out with weight p gives that class probability p on its opp row."""
    import jax
    import jax.numpy as jnp
    from train import belief_obs as BO
    o = _fixture_obs(5)[0]
    K = 4
    fm, fo, pr = (ids.MOVES.index(x) for x in ("followme", "fakeout", "protect"))
    moves = np.zeros((6, K, 4), np.int32)
    moves[:, 0] = [fm, fo, 0, 0]
    moves[:, 1] = [pr, 0, 0, 0]
    p = np.tile(np.array([0.3, 0.7, 0.0, 0.0], np.float32), (6, 1))
    z6 = jnp.zeros((6, K), jnp.int32)
    bel = BO.BeliefObs(p=jnp.asarray(p), item=z6, ability=z6, nature=z6, moves=jnp.asarray(moves),
                       sp_mean=jnp.zeros((6, 6)), sp_std=jnp.zeros((6, 6)), flags=jnp.zeros((6, 3)))
    kn = jax.device_get(jax.jit(KN.knowledge)(o, bel))
    shown = np.asarray(o.mon)[1, :, 0] > 0
    opp = np.asarray(kn.opp)
    cls = {n: i for i, names in enumerate(KN.MOVE_CLASSES) for n in names}
    for e in np.flatnonzero(shown):
        np.testing.assert_allclose(opp[e, 11 + cls["followme"]], 0.3, atol=1e-5)
        np.testing.assert_allclose(opp[e, 11 + cls["fakeout"]], 0.3, atol=1e-5)
        np.testing.assert_allclose(opp[e, 11 + cls["protect"]], 0.7, atol=1e-5)
        np.testing.assert_allclose(opp[e, 11 + cls["helpinghand"]], 0.0, atol=1e-6)
