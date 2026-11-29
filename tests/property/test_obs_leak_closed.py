"""08 §4 leak test for Bo1 observations (EngineConfig.closed_sheets) on real engine trajectories: hidden opponent
set data (sheet items / abilities / natures / moves, held items, abilities, can_mega, SP, stats, PP) never changes
observe(state, 0), every opponent item / ability / move the closed obs shows is one its sheet really has, and the
perspective symmetry holds. Compiles the full engine step (slow; run on a big box, not the 36 GB Mac).
The synthetic, step-free version is tests/unit/test_revealed.py."""
import jax
import numpy as np
import pytest

from harness.corpus import iter_battles, shard_files
from tests.unit.test_revealed import _eq, _perturb
from vgcjax.battle import revealed as RV
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex
from vgcjax.env import api
from vgcjax.env.symmetry import swap_sides
from vgcjax.interop.team import team_from_sets

pytestmark = pytest.mark.slow
CFG = EngineConfig(stage="core", max_turns=40, closed_sheets=True)


@pytest.fixture(scope="module")
def corpus(n_games=6, every=2):
    import pathlib
    import subprocess
    root = pathlib.Path(__file__).resolve().parents[2]
    out = root / "scratch" / "leak_src"
    if not out.exists():
        subprocess.run(["node", str(root / "oracle/bin/oracle.js"), "gen", "--n", "20", "--seed", "leak", "--workers", "4",
                        "--teams", "stage:core", "--out", str(out)], check=True, capture_output=True)
    dex = load_dex("core")
    stepf = jax.jit(lambda st, a, k: api.step(st, a, k, CFG, dex))
    maskf = jax.jit(lambda st: api.legal_masks(st, CFG, dex))
    res = []
    for g, b in enumerate(iter_battles(shard_files(out)[0])):
        if g >= n_games:
            break
        st = api.init(None, team_from_sets(b[0]["team_sets"]), CFG, dex)
        key = jax.random.PRNGKey(g)
        for i in range(30):
            key, k1, k2 = jax.random.split(key, 3)
            st, out_ = stepf(st, api.random_actions(k1, maskf(st), st.meta.phase), k2)
            if i % every == 1:
                res.append(st)
            if bool(out_.terminated):
                break
    return dex, res


def obs(st, dex, p=0):
    return jax.tree_util.tree_map(np.asarray, api.observe(st, p, CFG, dex))


def test_closed_hidden_perturbations_do_not_leak(corpus):
    dex, sts = corpus
    rng = np.random.default_rng(0)
    n_known = 0
    for st in sts:
        base = obs(st, dex)
        assert _eq(obs(_perturb(st, rng), dex), base)
        tm = st.team
        rv = RV.revealed(st)
        assert not bool(rv.overflow)
        for i in range(6):
            row = base.sheet[1, i]
            assert row[1] in (0, int(tm.item[1, i]))
            assert row[2] in (0, int(tm.ability[1, i]))
            for j in range(4):
                assert row[5 + j] == 0 or row[5 + j] in np.asarray(tm.moves[1, i])
            n_known += int((row[[1, 2, 5, 6, 7, 8]] > 0).sum())
    assert n_known > 0


def test_closed_perspective_symmetry(corpus):
    dex, sts = corpus
    for st in sts:
        assert _eq(obs(st, dex, 1), obs(swap_sides(st), dex, 0))
