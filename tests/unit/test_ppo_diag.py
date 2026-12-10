"""Design 13 L8-L12 trainer diagnostics on tiny synthetic inputs: episode metrics, species usage sums, PFSP weights;
plus (slow) the split and fused trainers agreeing on the new metrics with the mock env."""
import math

import jax.numpy as jnp
import numpy as np
import pytest

from train import ppo as PPO
from train.dash import loaders as L
from vgcjax.env import actions as A


def _info(**kw):
    """[T=1, B] rollout info with defaults; done everywhere unless given."""
    B = len(kw["learner_r"])
    base = dict(done=np.ones(B, bool), end_reason=np.ones(B, np.int32), turns=np.full(B, 5.0, np.float32),
                left_l=np.zeros(B, np.int32), left_o=np.zeros(B, np.int32), mega_l=np.zeros(B, np.int32),
                mega_o=np.zeros(B, np.int32), team_l=np.zeros(B, np.int32), pa_l=np.zeros(B, np.int32))
    base.update(kw)
    return {k: jnp.asarray(np.asarray(v)[None]) for k, v in base.items()}


def test_episode_metrics():
    n_bank = 10
    info = _info(learner_r=[1.0, -1.0, 0.0, 1.0, 1.0],
                 done=[True, True, True, True, False],
                 end_reason=[1, 1, 2, 3, 1],
                 turns=[1.0, 3.0, 40.0, 57.0, 9.0],
                 left_l=[2, 0, 1, 4, 3], left_o=[0, 3, 1, 0, 0],
                 mega_l=[1, 0, 0, 1, 1], mega_o=[0, 0, 1, 0, 0],
                 team_l=[3, 13, 25, 4, 4])            # kinds 0, 1, 2, 0, (0, not done)
    m = {k: np.asarray(v) for k, v in PPO.episode_metrics(info, n_bank).items()}
    assert m["end/ko"] == pytest.approx(0.5) and m["end/turn_cap"] == pytest.approx(0.25)
    assert m["end/tie"] == pytest.approx(0.25) and m["end/none"] == 0 and m["end/error"] == 0
    h = m["turns/hist"]
    assert h.shape == (PPO.TURN_NBINS,) and h.sum() == 4
    assert h[0] == 1 and h[1] == 1 and h[-1] == 2          # 1 -> [0,2), 3 -> [2,4), 40 and 57 -> [40, inf)
    mh = m["margin/hist"]
    assert mh.shape == (9,) and mh.sum() == 4
    assert mh[4 + 2] == 1 and mh[4 - 3] == 1 and mh[4] == 1 and mh[4 + 4] == 1
    assert m["margin/winner_left"] == pytest.approx((2 + 3 + 4) / 3)    # winners: learner 2, opp 3, learner 4
    assert m["ep/mega_rate"] == pytest.approx(0.5) and m["ep/mega_rate_opp"] == pytest.approx(0.25)
    assert m["team/meta/episodes"] == 2 and m["team/meta/win_rate"] == pytest.approx(1.0)
    assert m["team/mutated/episodes"] == 1 and m["team/mutated/win_rate"] == 0
    assert m["team/generated/episodes"] == 1 and m["team/generated/win_rate"] == 0
    assert "team/meta/episodes" not in PPO.episode_metrics(info, 0)


def test_episode_metrics_no_episodes():
    info = _info(learner_r=[0.0, 0.0], done=[False, False])
    m = PPO.episode_metrics(info, 4)
    assert all(np.all(np.isfinite(np.asarray(v))) for v in m.values())
    assert float(m["end/ko"]) == 0 and float(m["team/meta/win_rate"]) == 0


def test_usage_sums():
    # bank of 2 teams over a compact vocab of 7 species (index 0 unused)
    bank_sp = jnp.asarray([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]], jnp.int32)
    orders = [tuple(int(v) for v in o) for o in A.PREVIEW_ORDERS]
    pa0 = orders.index((0, 1, 2, 3))      # team 0 brings slots 0-3 -> species 1, 2, 3, 4 (leads 1 + 2)
    pa1 = orders.index((5, 2, 0, 1))      # team 1 brings slots 5, 2, 0, 1 -> species 1, 4, 6, 5 (leads 1 + 4)
    info = _info(learner_r=[1.0, -1.0, 1.0], done=[True, True, False], team_l=[0, 1 + 2 * 2, 0], pa_l=[pa0, pa1, pa0])
    S = 7
    u = {k: np.asarray(v) for k, v in PPO.usage_sums(info, bank_sp, S).items()}
    assert u["episodes"] == 2
    np.testing.assert_array_equal(u["team"], [0, 2, 2, 2, 2, 2, 2])
    np.testing.assert_array_equal(u["brought"], [0, 2, 1, 1, 2, 1, 1])
    np.testing.assert_array_equal(u["wins"], [0, 1, 1, 1, 1, 0, 0])
    pn = u["pair_n"].reshape(S, S)
    assert pn[1, 2] == 1 and pn[1, 4] == 1 and pn.sum() == 2      # unordered: min * S + max
    assert u["pair_wins"].reshape(S, S)[1, 2] == 1 and u["pair_wins"].sum() == 1


class _Cfg:
    def __init__(self, sampling="pfsp", power=1.0):
        self.league_sampling, self.pfsp_power = sampling, power


def test_pfsp_probs_numpy_matches_jax_and_loader():
    hw = np.array([5.0, 1.0, 0.0, 9.0])
    hg = np.array([6.0, 4.0, 0.0, 10.0])
    hu = np.array([0, 10, -1, 20])
    for cfg in (_Cfg(), _Cfg(power=2.0), _Cfg("uniform")):
        p_np = PPO.pfsp_probs(cfg, hw, hg, hu, xp=np)
        p_jx = np.asarray(PPO.pfsp_probs(cfg, jnp.asarray(hw, jnp.float32), jnp.asarray(hg, jnp.float32),
                                         jnp.asarray(hu), xp=jnp))
        p_ld = L.pfsp_probs(hw.tolist(), hg.tolist(), hu.tolist(), cfg.league_sampling, cfg.pfsp_power)
        assert p_np[2] == 0 and math.isclose(p_np.sum(), 1.0)
        np.testing.assert_allclose(p_np, p_jx, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(p_np, p_ld, rtol=1e-12, atol=1e-15)
    lg = PPO.pfsp_logits(_Cfg(), hw, hg, hu, xp=np)
    assert lg[1] == pytest.approx(math.log(1 - 2 / 6))           # (wins + 1) / (games + 2)


@pytest.mark.slow
def test_split_and_fused_agree_on_mock():
    """Trainer(split=True) and split=False give the same new metrics and usage sums (mock env, 2 updates)."""
    import jax
    from train import envs as E, policy as P, teams as TM
    mix = TM.build_mix("impl", "data/teams/real_sheets_mc_v1.jsonl", "data/teams/bank_core.npz", max_meta=50,
                       max_gen=50, verbose=False)
    env = E.MockEnv(mix)
    model = P.Policy(d_model=32, depth=1, n_heads=2, use_belief=False)
    cfg = PPO.PPOConfig(num_envs=8, num_steps=8, max_epochs=1, minibatch_size=64, num_opp_groups=2, hof_size=4,
                        hof_every=1, swap_every=1)
    res = []
    for split in (True, False):
        tr = PPO.Trainer(cfg, env, model, split=split)
        _, shp = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
        obs = jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape[1:], s.dtype), shp.obs)
        ts = tr.init_state(jax.random.PRNGKey(0), obs)
        carry = tr.init_carry(jax.random.PRNGKey(1), ts)
        for _ in range(2):
            ts, carry, m = tr.train_step(ts, carry)
        u, carry = tr.take_usage(carry)
        assert float(np.asarray(carry.usage["episodes"])) == 0
        res.append((jax.device_get(m), u))
    (m1, u1), (m2, u2) = res
    for k in ("turns/hist", "margin/hist", "end/ko", "ep/mega_rate", "team/meta/episodes", "entropy_norm",
              "entropy_preview", "grad_clip_frac"):
        np.testing.assert_allclose(np.asarray(m1[k]), np.asarray(m2[k]), rtol=1e-4, atol=1e-5, err_msg=k)
    for k in u1:
        np.testing.assert_allclose(u1[k], u2[k], err_msg=k)
    assert u1["episodes"] > 0 and u1["brought"].sum() == 4 * u1["episodes"]


def test_target_kl_stop_skips_minibatches():
    """Once approx KL passes target_kl the remaining minibatches are skipped (lax.cond). With a tiny target: the first
    minibatch has KL 0 (params = rollout params), the second passes it, the rest are skipped; the metrics average the
    two used minibatches (no zero rows from the skipped ones) and params still move."""
    import jax
    from train import envs as E, policy as P, teams as TM
    mix = TM.build_mix("impl", "data/teams/real_sheets_mc_v1.jsonl", "data/teams/bank_core.npz", max_meta=50,
                       max_gen=50, verbose=False)
    env = E.MockEnv(mix)
    model = P.Policy(d_model=32, depth=1, n_heads=2, use_belief=False)
    cfg = PPO.PPOConfig(num_envs=8, num_steps=8, max_epochs=2, minibatch_size=32, num_opp_groups=2, hof_size=4,
                        hof_every=1, swap_every=1)
    out = {}
    for tk in (1e-12, 0.0):
        tr = PPO.Trainer(cfg, env, model, split=True)
        _, shp = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
        obs = jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape[1:], s.dtype), shp.obs)
        ts = tr.init_state(jax.random.PRNGKey(0), obs)
        ts = ts.replace(hp=dict(ts.hp, target_kl=jnp.asarray(tk, jnp.float32)))
        carry = tr.init_carry(jax.random.PRNGKey(1), ts)
        p0 = jax.device_get(ts.params)                                  # train_step donates its inputs
        ts, carry, m = tr.train_step(ts, carry)
        moved = sum(float(jnp.abs(a - b).sum()) for a, b in zip(jax.tree_util.tree_leaves(ts.params),
                                                                 jax.tree_util.tree_leaves(p0)))
        out[tk] = (jax.device_get(m), moved, tr.n_mb)
    m_stop, moved_stop, nmb = out[1e-12]
    m_all, moved_all, _ = out[0.0]
    assert nmb >= 3 and float(m_stop["epochs_used"]) == pytest.approx(2.0 / nmb)   # 2 of max_epochs * nmb
    assert float(m_all["epochs_used"]) == pytest.approx(cfg.max_epochs)
    assert moved_stop > 0 and moved_all > moved_stop
    for k in ("approx_kl", "grad_norm"):
        assert float(m_stop[k]) > 0, k                                    # not diluted by skipped zero rows


def test_entropy_floor_controller_and_old_ckpt(tmp_path):
    """Entropy floor: with a floor above the policy's normalised entropy the per-phase coefficient rises after an
    update (bounded by ent_coef_max); with floors 0 it stays at ent_coef. A checkpoint saved before the floor's
    hyperparameters existed loads with fill_missing."""
    import jax
    from train import ckpt as CK, envs as E, policy as P, teams as TM
    mix = TM.build_mix("impl", "data/teams/real_sheets_mc_v1.jsonl", "data/teams/bank_core.npz", max_meta=50,
                       max_gen=50, verbose=False)
    env = E.MockEnv(mix)
    model = P.Policy(d_model=32, depth=1, n_heads=2, use_belief=False)
    cfg = PPO.PPOConfig(num_envs=8, num_steps=8, max_epochs=1, minibatch_size=64, num_opp_groups=2, hof_size=4,
                        hof_every=1, swap_every=1)
    _, shp = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
    obs = jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape[1:], s.dtype), shp.obs)
    res = {}
    for fl in (0.0, 1.5):                       # 1.5: above any normalised entropy (a fresh policy is ~uniform)
        tr = PPO.Trainer(cfg, env, model, split=True)
        ts = tr.init_state(jax.random.PRNGKey(0), obs, PPO.default_hp(ent_coef=0.01, ent_floor_preview=fl,
                                                                      ent_floor_battle=fl, ent_coef_max=0.05))
        carry = tr.init_carry(jax.random.PRNGKey(1), ts)
        for _ in range(3):
            ts, carry, m = tr.train_step(ts, carry)
        res[fl] = (float(ts.hp["ent_coef_preview"]), float(ts.hp["ent_coef_battle"]))
        if fl == 0.0:
            tree = jax.device_get({"ts": ts, "train_seconds": 1.0})
            old = dict(tree["ts"].hp)
            for k in ("ent_floor_preview", "ent_floor_battle", "ent_adapt", "ent_coef_max", "ent_coef_preview",
                      "ent_coef_battle"):
                old.pop(k)
            CK.save(tmp_path / "old.msgpack", {"ts": tree["ts"].replace(hp=old), "train_seconds": 1.0})
            back = CK.load(tmp_path / "old.msgpack", tree, fill_missing=True)
            assert float(back["ts"].hp["lr"]) == pytest.approx(float(tree["ts"].hp["lr"]))
            assert "ent_coef_preview" not in CK.saved_keys(tmp_path / "old.msgpack", ("ts", "hp"))
    assert res[0.0] == pytest.approx((0.01, 0.01))
    assert 0.01 < res[1.5][1] <= 0.05 + 1e-6 and 0.01 < res[1.5][0] <= 0.05 + 1e-6


def test_hl_gauss_value_head_and_scalar_ckpt_resume(tmp_path):
    """HL-Gauss targets are distributions whose mean is the target; a value_bins trainer runs finite updates on the
    mock env; a scalar-value-head checkpoint restores into a value_bins template (fill_missing: the resized head and
    its optimizer moments keep the template's fresh init, everything else is restored)."""
    import jax
    from train import ckpt as CK, envs as E, policy as P, teams as TM
    g = jnp.asarray([-1.0, -0.37, 0.0, 0.5, 1.0])
    t = P.hl_gauss_target(g, 51)
    np.testing.assert_allclose(np.asarray(t.sum(-1)), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.asarray((t * P.value_centers(51)).sum(-1)), np.asarray(g), atol=2e-3)
    mix = TM.build_mix("impl", "data/teams/real_sheets_mc_v1.jsonl", "data/teams/bank_core.npz", max_meta=50,
                       max_gen=50, verbose=False)
    env = E.MockEnv(mix)
    cfg = PPO.PPOConfig(num_envs=8, num_steps=8, max_epochs=1, minibatch_size=64, num_opp_groups=2, hof_size=4,
                        hof_every=1, swap_every=1)
    _, shp = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
    obs = jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape[1:], s.dtype), shp.obs)
    states = {}
    for nb in (0, 51):
        model = P.Policy(d_model=32, depth=1, n_heads=2, use_belief=False, value_bins=nb)
        tr = PPO.Trainer(cfg, env, model, split=True)
        ts = tr.init_state(jax.random.PRNGKey(0), obs)
        carry = tr.init_carry(jax.random.PRNGKey(1), ts)
        for _ in range(2):
            ts, carry, m = tr.train_step(ts, carry)
        assert np.isfinite(float(m["v_loss"])) and float(m["nonfinite/params"]) == 0
        states[nb] = jax.device_get(ts)
    CK.save(tmp_path / "scalar.msgpack", {"ts": states[0], "train_seconds": 0.0})
    back = CK.load(tmp_path / "scalar.msgpack", {"ts": states[51], "train_seconds": 0.0}, fill_missing=True)["ts"]
    v2 = back.params["params"]["v2"]["kernel"]
    assert v2.shape[-1] == 51
    np.testing.assert_array_equal(np.asarray(back.params["params"]["v1"]["kernel"]),
                                  np.asarray(states[0].params["params"]["v1"]["kernel"]))


def test_magnet_kl():
    """Magnet KL: the rollout records the magnet's log-probs, the loss reports a finite non-negative kl_magnet, the
    magnet stays fixed between resets and equals the params right after a reset (every magnet_every updates)."""
    import jax
    from train import envs as E, policy as P, teams as TM
    mix = TM.build_mix("impl", "data/teams/real_sheets_mc_v1.jsonl", "data/teams/bank_core.npz", max_meta=50,
                       max_gen=50, verbose=False)
    env = E.MockEnv(mix)
    model = P.Policy(d_model=32, depth=1, n_heads=2, use_belief=False)
    cfg = PPO.PPOConfig(num_envs=8, num_steps=8, max_epochs=1, minibatch_size=64, num_opp_groups=2, hof_size=4,
                        hof_every=1, swap_every=1, magnet_every=3)
    tr = PPO.Trainer(cfg, env, model, split=True)
    _, shp = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
    obs = jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape[1:], s.dtype), shp.obs)
    ts = tr.init_state(jax.random.PRNGKey(0), obs, PPO.default_hp(magnet_coef=0.05))
    carry = tr.init_carry(jax.random.PRNGKey(1), ts)
    leaf = lambda t: np.asarray(jax.tree_util.tree_leaves(t)[0]).copy()  # noqa: E731
    m0 = leaf(ts.magnet)
    kls = []
    for u in range(1, 4):
        ts, carry, m = tr.train_step(ts, carry)
        kls.append(float(m["kl_magnet"]))
        if u < 3:
            np.testing.assert_array_equal(leaf(ts.magnet), m0)          # fixed between resets
    np.testing.assert_array_equal(leaf(ts.magnet), leaf(ts.params))     # reset at update 3
    assert all(np.isfinite(k) and k >= -1e-6 for k in kls) and kls[-1] > 0
