"""Replay capture on disk (train/replays.py: picking, index rows, retention) and materialisation for the viewer
(train/dash/replay.py), end to end on the mock env (Trainer.evaluate_capture -> npz -> battle.json)."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from train import replays as RP
from train.dash import replay as RPL

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_pick_uniform_over_all_battles():
    rng = np.random.default_rng(0)
    got = RP.pick(rng, 5, 32, 10)
    assert sum(len(v) for v in got.values()) == 10
    assert all(0 <= k < 5 and all(0 <= e < 32 for e in v) and v == sorted(set(v)) for k, v in got.items())
    # fewer battles than requested: all of them
    assert sum(len(v) for v in RP.pick(rng, 1, 4, 10).values()) == 4
    # not per opponent: over many draws every opponent's share is ~ 1 / n_opps
    cnt = np.zeros(5)
    for i in range(400):
        for k, v in RP.pick(np.random.default_rng(i), 5, 32, 10).items():
            cnt[k] += len(v)
    assert np.allclose(cnt / cnt.sum(), 0.2, atol=0.03)
    assert RP.pad_idx([3, 7], 4).tolist() == [3, 7, 3, 3]


def _row(u, i=0):
    return dict(id=f"u{u}-x-e{i}", update=u, opponent="random", opp_kind=0, env=i, learner_seat=i % 2, outcome="win",
                turns=5 + i, steps=8, end_reason="ko", err_flags=0, errors=[], events_overflow=0,
                team_l=["garchomp"], team_o=["incineroar"], max_value_swing=0.1 * i, file=f"u{u}/u{u}-x-e{i}.npz")


def _fake_run(tmp_path, updates):
    root = tmp_path / "replays"
    for u in updates:
        (root / f"u{u}").mkdir(parents=True)
        (root / f"u{u}" / f"u{u}-x-e0.npz").write_bytes(b"x")
    with open(root / "index.jsonl", "w") as f:
        for u in updates:
            f.write(json.dumps(_row(u)) + "\n")
    return str(tmp_path)


def test_best_snapshot_and_kept():
    assert RP.best_snapshot({"random": 0.0, "heuristic": 900.0, "u10": 300.0, "u20": 450.0, "u30": float("nan")}) == 20
    assert RP.best_snapshot({"random": 0.0}) is None
    assert RP.kept_updates([10, 20, 30, 40, 50], 20) == {20, 30, 40, 50}
    assert RP.kept_updates([10, 20, 30, 40, 50], 50) == {30, 40, 50}
    assert RP.kept_updates([10, 20], 99) == {10, 20}                    # best never captured: recent only


def test_retain_prunes_dirs_and_index(tmp_path):
    d = _fake_run(tmp_path, [10, 20, 30, 40, 50])
    out = RP.retain(d, {"u20": 500.0, "u50": 100.0, "random": 0.0})
    assert out["best"] == 20 and out["kept"] == [20, 30, 40, 50] and out["removed"] == [10]
    assert sorted(os.listdir(os.path.join(d, "replays"))) == ["index.jsonl", "u20", "u30", "u40", "u50"]
    assert [r["update"] for r in RP.read_index(d)] == [20, 30, 40, 50]
    # the best moves on: the old best is pruned once it is neither best nor recent
    os.makedirs(os.path.join(d, "replays", "u60"))
    with open(os.path.join(d, "replays", "index.jsonl"), "a") as f:
        f.write(json.dumps(_row(60)) + "\n")
    out = RP.retain(d, {"u20": 500.0, "u60": 900.0})
    assert out["kept"] == [40, 50, 60] and out["removed"] == [20, 30]
    assert [r["update"] for r in RP.read_index(d)] == [40, 50, 60]


def test_query_filters():
    rows = [_row(10, 0), _row(10, 1), _row(20, 2), dict(_row(30, 3), outcome="loss", errors=["ERR_INVARIANT"]),
            dict(_row(30, 4), team_o=["kingambit"], end_reason="turn_cap")]
    ids = lambda q: [r["id"] for r in RPL.query(rows, q)]  # noqa: E731
    assert len(ids({})) == 5
    assert ids({"update_min": "20", "update_max": "30"}) == ["u20-x-e2", "u30-x-e3", "u30-x-e4"]
    assert ids({"outcome": "loss"}) == ["u30-x-e3"] and ids({"errors": "1"}) == ["u30-x-e3"]
    assert ids({"species": "King"}) == ["u30-x-e4"] and ids({"end_reason": "turn_cap"}) == ["u30-x-e4"]
    assert ids({"turns_min": "7", "turns_max": "8"}) == ["u20-x-e2", "u30-x-e3"]
    assert ids({"swing_min": "0.35"}) == ["u30-x-e4"]
    f = RPL.facets(rows)
    assert f["updates"] == [10, 20, 30] and f["turns"] == [5, 9]


def test_constants():
    from train import ppo as PPO
    from vgcjax.battle import state as S
    from vgcjax.env import actions as A
    assert RP.NE == S.NE and RP.END_REASONS == PPO.END_REASONS == RPL.END_REASONS
    assert (RPL.PREVIEW_ORDERS == np.asarray(A.PREVIEW_ORDERS)).all()


@pytest.fixture(scope="module")
def mock_capture(tmp_path_factory):
    """Capture 3 battles on the mock env (Bo1 priors: belief path) with a tiny policy; write them like an evaluation."""
    import jax
    import jax.numpy as jnp

    from train import envs as E, policy as P, ppo as PPO, teams as TM
    from vgcjax.agent import belief as BL
    tmap = jax.tree_util.tree_map
    mix = TM.build_mix("impl", os.path.join(ROOT, "data/teams/real_sheets_mc_v1.jsonl"),
                       os.path.join(ROOT, "data/teams/bank_core.npz"), max_meta=200)
    pri = BL.load_priors(os.path.join(ROOT, "data/priors/set_priors_bo1.npz"))
    env = E.MockEnv(mix, pri=pri)
    model = P.Policy(d_model=32, depth=1, n_heads=2, use_belief=True)
    tr = PPO.Trainer(PPO.PPOConfig(num_envs=8, num_steps=4, minibatch_size=32, num_opp_groups=2, hof_size=2), env,
                     model)
    _, o = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
    ts = tr.init_state(jax.random.PRNGKey(0), tmap(lambda s: jnp.zeros(s.shape[1:], s.dtype), o.obs))
    envs = [1, 4, 6]
    plain = jax.device_get(tr.evaluate(ts.params, ts.params, jax.random.PRNGKey(3), jnp.asarray(2), 8, 60))
    summ, cap = tr.evaluate_capture(ts.params, ts.params, jax.random.PRNGKey(3), jnp.asarray(2), 8, 60,
                                    RP.pad_idx(envs, 4))
    d = str(tmp_path_factory.mktemp("run"))
    rows = RP.write_capture(d, 10, "u0", 2, cap, envs)
    return dict(dir=d, rows=rows, cap=cap, plain=plain, summ=jax.device_get(summ), envs=envs)


def test_capture_does_not_change_results(mock_capture):
    for k, v in mock_capture["plain"].items():
        assert float(v) == pytest.approx(float(mock_capture["summ"][k])), k


def test_capture_rows(mock_capture):
    rows = mock_capture["rows"]
    assert [r["env"] for r in rows] == mock_capture["envs"]
    assert [r["learner_seat"] for r in rows] == [1, 0, 0]
    assert RP.read_index(mock_capture["dir"]) == rows
    for r in rows:
        assert r["outcome"] in ("win", "loss", "draw") and r["end_reason"] in ("ko", "turn_cap")
        assert len(r["team_l"]) == 6 and len(r["brought_l"]) == 4 and set(r["brought_l"]) <= set(r["team_l"])
        assert len(r["brought_o"]) == 4 and set(r["brought_o"]) <= set(r["team_o"])
        assert r["entropy_norm"] is not None and 0 <= r["entropy_norm"] <= 1.0001
        assert r["values"] and r["min_value"] == pytest.approx(min(r["values"]), abs=1e-3)
        assert r["events_overflow"] == 0
        z = np.load(os.path.join(mock_capture["dir"], "replays", r["file"]))
        meta = json.loads(str(z["meta"]))
        assert meta["env"] == r["env"] and len(z["turn"]) == meta["n_steps"] and z["done"][-1] == meta["finished"]
        assert z["done"][:-1].sum() == 0                                  # the first battle only
        assert z["step_keys"].shape == (meta["n_steps"], 2) and "intro_o/value" in z.files


def test_materialise(mock_capture):
    for r in mock_capture["rows"]:
        path = os.path.join(mock_capture["dir"], "replays", r["file"])
        b = RPL.cached(path)
        assert os.path.exists(path[:-4] + ".battle.json") and RPL.cached(path)["_cache"] == b["_cache"]
        json.dumps(b, allow_nan=False)
        m = b["meta"]
        assert m["outcome"] == r["outcome"] and m["turns"] == r["turns"] and m["has_belief"] and m["has_events"]
        assert len(b["steps"]) == r["steps"]
        assert len(b["boards"]) == len(np.load(path)["dec_step"]) + 1     # + the end
        assert b["protocol"][0].startswith("|gametype|") and "|start|" in b["protocol"]
        assert b["protocol"][-1].startswith(("|win|", "|tie|"))
        for st in b["steps"]:
            a, e = st["lines"]
            assert all(ev["line"] is None or a <= ev["line"] < e for ev in st["events"])
        # every board has both sides; the truth view shows each side's 4 brought mons once past preview
        for bd in b["boards"][1:]:
            for s in range(2):
                assert len(bd["views"]["truth"]["sides"][s]["mons"]) == 4
        decs = b["decisions"]
        assert decs and all(d["seat"] in (0, 1) for d in decs) and decs[0]["kind"] == "preview"
        mv = [d for d in decs if d["kind"] == "move"]
        assert mv and all(d["slot_a"] and abs(sum(x["p"] for x in d["slot_a"])) <= 1.0001 for d in mv)
        assert all(d["chosen"]["label"] for d in decs)
        assert b["beliefs"] and len(b["beliefs"][0]["slots"]) == 6
        # the policy's knowledge inputs per move decision, types on the boards, belief marginals
        assert all("knowledge" in d and "knowledge_error" not in d for d in mv), [d.get("knowledge_error") for d in mv]
        assert any(m["vs"] for d in mv for sl in d["knowledge"]["moves"] for m in sl["moves"])
        assert all(m.get("types") for bd in b["boards"][1:] for m in bd["views"]["truth"]["sides"][0]["mons"]
                   if m["species"])
        sl = b["beliefs"][-1]["slots"][0]
        assert sl["marg"]["item"] and abs(sum(x["p"] for x in sl["marg"]["moves"][:4])) > 0


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_mock_protocol_round_trip(mock_capture):
    """The materialised protocol lines reduce (oracle/lib/protocol.js) back to each step's engine records."""
    cases, expect = [], []
    for r in mock_capture["rows"]:
        b = RPL.cached(os.path.join(mock_capture["dir"], "replays", r["file"]))
        names = [[b["teams"][s]["sheets"][i]["name"] for i in b["teams"][s]["brought"]] for s in range(2)]
        for st in b["steps"]:
            lines = [b["protocol"][ev["line"]] for ev in st["events"] if ev["line"] is not None]
            cases.append(dict(names=names, lines=lines))
            expect.append([{k: ev[k] for k in ("kind", "actor", "target", "move", "v1", "v2", "flags")}
                           for ev in st["events"]])
    out = subprocess.run(["node", os.path.join(ROOT, "tests/fixtures/dash/reduce_lines.js")],
                         input=json.dumps(dict(cases=cases)), capture_output=True, text=True, check=True)
    got = json.loads(out.stdout)
    norm = lambda rs: [{k: x[k] for k in ("kind", "actor", "target", "move", "v1", "v2", "flags")} for x in rs]  # noqa
    assert [norm(g) for g in got] == expect


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_viewer_frames_on_mock_capture(mock_capture, tmp_path):
    """The viewer's frame logic (replay_model.js under node) over the mock-env battles: every active mon on every frame
    of every perspective has a species (the team-preview board used to reach the lead switch-ins blank)."""
    from tests.unit.test_dash_replay_view import walk
    paths = []
    for r in mock_capture["rows"]:
        p = tmp_path / (r["id"] + ".json")
        p.write_text(json.dumps(RPL.cached(os.path.join(mock_capture["dir"], "replays", r["file"]))))
        paths.append(str(p))
    res = walk(paths)
    assert res["problems"] == [], res["problems"]
    assert res["stats"]["frames"] > 0
