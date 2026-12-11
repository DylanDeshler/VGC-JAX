"""train/kn_referee.py on true PS boards: the arena fixture battles re-run by arena/tools/gen_views.js --replay with
snapshots (PS's omniscient state at each decision), observed with closed sheets. The knowledge calc given the true
opponent sets (formula error) must track the engine's exact damage."""
import json
import os
import subprocess
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _states(max_n=96):
    ps = os.environ.get("PS_ROOT")
    if not ps:
        pytest.skip("PS_ROOT unset (needs the oracle to rebuild snapshots)")
    import zstandard
    with tempfile.TemporaryDirectory() as d:
        old, new = os.path.join(d, "old.jsonl"), os.path.join(d, "new.jsonl")
        with open(os.path.join(ROOT, "tests/fixtures/arena/views.jsonl.zst"), "rb") as f, open(old, "wb") as g:
            g.write(zstandard.ZstdDecompressor().stream_reader(f).read())
        subprocess.run(["node", "arena/tools/gen_views.js", "--replay", old, "--snap", "1", "--out", new], cwd=ROOT,
                       check=True, capture_output=True)
        from vgcjax.battle.snapshot import from_ps_snapshot
        out = []
        for ln in open(new):
            b = json.loads(ln)
            for dd in b["decisions"]:
                if dd["phase"] == "move" and dd.get("snap"):
                    out.append(from_ps_snapshot(dd["snap"], b["team_sets"]))
        return out[:: max(1, len(out) // max_n)][:max_n]


@pytest.mark.slow          # compiles the engine's damage path: run on the lab box, not the Mac
def test_formula_error_small_on_true_boards():
    import jax
    from train import kn_referee as R
    from vgcjax.config import EngineConfig
    from vgcjax.core.dex import load_dex
    from vgcjax.env import api
    cfg = EngineConfig(stage="impl", max_turns=40, closed_sheets=True, events=True)
    dex = load_dex("impl")
    sts = _states()
    batch = jax.tree_util.tree_map(lambda *x: np.stack(x), *sts)
    raws = []
    for p in (0, 1):
        obs = jax.jit(jax.vmap(lambda s: api.observe(s, p, cfg, dex)))(batch)
        bel = jax.vmap(lambda s: R.true_belief(s, p))(batch)            # the belief is irrelevant to formula error
        raws.append(jax.device_get(jax.jit(lambda s, o, b: R.referee_raw(s, o, b, p, cfg, dex))(batch, obs, bel)))
    raw = {k: np.concatenate([r[k] for r in raws]) for k in raws[0]}
    res = R.summarize(raw)
    f = res["formula_out"]
    assert f["n"] > 200, res
    assert f["rel_med"] < 0.05 and f["within10"] > 0.85, res
    assert res["formula_in"]["rel_med"] < 0.05, res
    assert res["ko_agree"]["formula_out"] > 0.95, res
    # immunity: both flags implement PS's runImmunity (type chart, grounded, Scrappy / ignoreImmunity) on the same
    # board, so they should agree exactly up to the calc's type-changing approximations (-ate, Weather Ball, ...)
    assert res["immune_agree_out"] >= 0.99, res
    # ability absorbs (Flash Fire, Volt Absorb ...): the calc marks them immune (PS: -immune at TryHit)
    if res["absorb_flagged_by_calc"] is not None:
        assert res["absorb_flagged_by_calc"] >= 0.99, res
    print(json.dumps(res, indent=1))
