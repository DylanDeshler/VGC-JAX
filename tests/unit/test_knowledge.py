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
        assert kn.move.shape == (2, 4, 3, 4) and kn.own.shape == (4, KN.D_OWN) and kn.opp.shape == (4, KN.D_OPP)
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
