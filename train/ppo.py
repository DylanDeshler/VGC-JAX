"""PPO self-play core: one jitted `train_step` = rollout (env + current policy + league opponents, lax.scan) + GAE +
minibatch epochs; one jitted `evaluate` for baseline matches. No host round-trips inside either.

Layout. B envs, each with a fixed learner seat (alternating 0 / 1 by env index when seat_random, else 0); the other seat
is the opponent. Envs are split into G contiguous groups (num_opp_groups); per rollout each group's opponent is the
current policy (probability latest_frac) or one hall-of-fame snapshot (uniform or PFSP over filled slots). The HoF is
a ring buffer of hof_size parameter pytrees stacked on device ([H, ...] leaves); opponent actions are one vmap over
groups of the gathered snapshot parameters. Groups whose opponent is the current policy train both seats
(train_both_seats); otherwise only the learner seat trains.

Transitions. Every env step both players act; a player's step is a training sample only where it had a real decision
(StepOut.has_decision of the obs it acted on) and its seat is trainable. GAE runs per (env, seat) over that player's own
decision sub-sequence: non-decision steps carry the next decision's value / advantage backwards and accumulate reward,
so lambda-weighting and discounting count decisions, not env steps. Episode ends (terminated | truncated) cut the
recursion; a truncated end bootstraps from V(final_obs) when bootstrap_truncation (extra forward pass on final_obs),
else it is treated as terminal with the env's reward (the engine's default turn cap is a tiebreak terminal, so
truncation does not occur unless EngineConfig.turn_cap_outcome == 'truncate').
Reward: StepOut.reward (zero-sum terminal), plus optional potential-based shaping F = gamma Phi(s') - Phi(s) with
Phi = shaping_coef * (own HP-fraction sum - opponent's) / 4 and Phi(terminal) = 0 (off by default).
Loss: clipped surrogate + vf_coef * (optionally clipped) value MSE - ent_coef * entropy + klu_coef * KL(U || pi)
(Jaxcalibur's zero-avoiding regulariser), advantages normalised over the trainable samples of the whole batch.
"""
from __future__ import annotations

import dataclasses
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from train import belief_obs as BO, bots, policy as P

F32, I32 = jnp.float32, jnp.int32
tmap = jax.tree_util.tree_map


@dataclasses.dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 1024
    num_steps: int = 64
    update_epochs: int = 2
    num_minibatches: int = 8
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    vf_clip: float = 0.0          # > 0: PPO2 value clipping
    ent_coef: float = 0.01
    klu_coef: float = 0.0
    max_grad_norm: float = 1.0
    shaping_coef: float = 0.0
    bootstrap_truncation: bool = False
    # league
    num_opp_groups: int = 8
    latest_frac: float = 0.8
    hof_size: int = 16
    hof_every: int = 50
    league_sampling: str = "pfsp"   # 'uniform' | 'pfsp'
    pfsp_power: float = 1.0
    league_decay: float = 0.99      # EMA decay of the per-slot win / game counts (per update)
    train_both_seats: bool = True
    seat_random: bool = True


@struct.dataclass
class TrainState:
    params: dict
    opt_state: optax.OptState
    hof: dict              # params stacked [H, ...]
    hof_update: jax.Array  # i32[H] update the snapshot was taken at (-1 = empty)
    hof_wins: jax.Array    # f32[H] EMA learner wins vs slot
    hof_games: jax.Array   # f32[H]
    update: jax.Array      # i32
    key: jax.Array


@struct.dataclass
class Carry:
    env_state: object
    out: object            # StepOut [B]
    learner_seat: jax.Array  # i32[B]
    opp_slot: jax.Array    # i32[G] (-1 = current policy)
    phi: jax.Array         # f32[B,2]


def make_optimizer(lr_schedule, max_grad_norm, b1=0.9, b2=0.999, weight_decay=0.0):
    return optax.chain(optax.clip_by_global_norm(max_grad_norm) if max_grad_norm > 0 else optax.identity(),
                       optax.adamw(lr_schedule, b1=b1, b2=b2, eps=1e-5, weight_decay=weight_decay))


def seat_take(x, seat):
    """x [B, 2, ...] -> [B, ...] at seat[b]."""
    return jnp.take_along_axis(x, seat.reshape((-1, 1) + (1,) * (x.ndim - 2)), axis=1)[:, 0]


def phi_of(shaping, coef):
    hpf = shaping[..., 0]                                                       # [B,2] (seat order)
    return coef * (hpf - hpf[..., ::-1]) / 4.0


def gae(reward, value, done, trunc, v_final, dmask, last_value, gamma, lam):
    """All [T,B,2] except done/trunc [T,B] and last_value [B,2]. Returns (adv, ret) [T,B,2] (valid where dmask)."""
    def body(c, x):
        nv, na, racc = c
        r, v, d, tr, vf, m = x
        d2, tr2 = d[:, None], tr[:, None]
        nv = jnp.where(d2, jnp.where(tr2, vf, 0.0), nv)
        na = jnp.where(d2, 0.0, na)
        racc = jnp.where(d2, 0.0, racc)
        tot = r + racc
        delta = tot + gamma * nv - v
        adv = delta + gamma * lam * na
        c2 = (jnp.where(m, v, nv), jnp.where(m, adv, na), jnp.where(m, 0.0, tot))
        return c2, jnp.where(m, adv, 0.0)
    init = (last_value, jnp.zeros_like(last_value), jnp.zeros_like(last_value))
    _, adv = jax.lax.scan(body, init, (reward, value, done, trunc, v_final, dmask), reverse=True)
    return adv, adv + value


class Trainer:
    def __init__(self, cfg: PPOConfig, env, model: P.Policy, optimizer):
        self.cfg, self.env, self.model, self.opt = cfg, env, model, optimizer
        assert cfg.num_envs % cfg.num_opp_groups == 0
        self.B, self.G = cfg.num_envs, cfg.num_opp_groups
        self.train_step = jax.jit(self._train_step, donate_argnums=(0, 1))
        self.evaluate = jax.jit(self._evaluate, static_argnums=(4, 5))
        self.init_carry = jax.jit(self._init_carry)

    # ------------------------------------------------------------------ init
    def init_state(self, key, sample_obs):
        k_p, k_s = jax.random.split(key)
        params = self.model.init(k_p, sample_obs, None)
        H = self.cfg.hof_size
        hof = tmap(lambda x: jnp.broadcast_to(x, (H,) + x.shape).copy(), params)
        return TrainState(params=params, opt_state=self.opt.init(params), hof=hof,
                          hof_update=jnp.full(H, -1, I32).at[0].set(0), hof_wins=jnp.zeros(H, F32),
                          hof_games=jnp.zeros(H, F32), update=jnp.zeros((), I32), key=k_s)

    def _init_carry(self, key, ts: TrainState):
        k_env, k_opp = jax.random.split(key)
        es, out = jax.vmap(self.env.reset)(jax.random.split(k_env, self.B))
        seat = (jnp.arange(self.B) % 2).astype(I32) if self.cfg.seat_random else jnp.zeros(self.B, I32)
        return Carry(env_state=es, out=out, learner_seat=seat, opp_slot=self._sample_opps(k_opp, ts),
                     phi=phi_of(out.shaping, self.cfg.shaping_coef))

    def _sample_opps(self, key, ts: TrainState):
        c = self.cfg
        k1, k2 = jax.random.split(key)
        filled = ts.hof_update >= 0
        if c.league_sampling == "pfsp":
            wr = (ts.hof_wins + 1.0) / (ts.hof_games + 2.0)
            logits = c.pfsp_power * jnp.log(jnp.clip(1.0 - wr, 1e-3, 1.0))
        else:
            logits = jnp.zeros_like(ts.hof_wins)
        logits = jnp.where(filled, logits, -jnp.inf)
        slots = jax.random.categorical(k1, logits, shape=(self.G,))
        latest = jax.random.uniform(k2, (self.G,)) < c.latest_frac
        return jnp.where(latest, -1, slots).astype(I32)

    # ------------------------------------------------------------------ rollout
    def _policy_both(self, params, obs, key):
        """obs [B,2,...] -> action, logp, value [B,2] under params."""
        flat = tmap(lambda x: x.reshape((-1,) + x.shape[2:]), obs)
        ks = jax.random.split(key, flat.meta.shape[0])
        a, lp, v = jax.vmap(lambda o, k: P.act(self.model, params, o, k))(flat, ks)
        return tuple(x.reshape(self.B, 2) for x in (a, lp, v))

    def _opp_actions(self, ts, carry, obs, key):
        """Snapshot actions at each env's opponent seat [B] (groups vmapped over their gathered params)."""
        G, Bg = self.G, self.B // self.G
        opp_seat = 1 - carry.learner_seat
        o = tmap(lambda x: seat_take(x, opp_seat).reshape((G, Bg) + x.shape[2:]), obs)
        gp = tmap(lambda h: h[jnp.maximum(carry.opp_slot, 0)], ts.hof)
        ks = jax.random.split(key, self.B).reshape(G, Bg, -1)

        def group(p, og, kg):
            return jax.vmap(lambda ob, k: P.act(self.model, p, ob, k)[0])(og, kg)
        return jax.vmap(group)(gp, o, ks).reshape(self.B)

    def _rollout(self, ts: TrainState, carry: Carry, key):
        c = self.cfg
        is_latest = jnp.repeat(carry.opp_slot < 0, self.B // self.G)                 # [B]
        seat_ar = jnp.arange(2)[None, :]
        own = seat_ar == carry.learner_seat[:, None]                                  # [B,2]
        trainable_seat = own | (is_latest[:, None] & c.train_both_seats)

        def step(cr, k):
            k_c, k_o, k_e = jax.random.split(k, 3)
            obs = cr.out.obs
            a_c, lp, v = self._policy_both(ts.params, obs, k_c)
            a_o = self._opp_actions(ts, cr, obs, k_o)
            opp_seat = ~own
            use_snap = opp_seat & ~is_latest[:, None]
            actions = jnp.where(use_snap, a_o[:, None], a_c)
            es, out, stats = jax.vmap(self.env.step)(cr.env_state, actions, jax.random.split(k_e, self.B))
            done = out.terminated | out.truncated
            phi_next = phi_of(out.shaping, c.shaping_coef)
            r = out.reward + jnp.where(done[:, None], 0.0, c.gamma * phi_next) - cr.phi
            if c.bootstrap_truncation:
                ff = tmap(lambda x: x.reshape((-1,) + x.shape[2:]), out.final_obs)
                vf = jax.vmap(lambda o: P.value_only(self.model, ts.params, o))(ff).reshape(self.B, 2)
            else:
                vf = jnp.zeros((self.B, 2), F32)
            tr = dict(obs=obs, action=actions, logp=lp, value=v, reward=r, done=done, trunc=out.truncated,
                      v_final=vf, mask=cr.out.has_decision & trainable_seat)
            lr_ = seat_take(out.reward, cr.learner_seat)
            info = dict(done=done, learner_r=lr_, turns=stats.turns.astype(F32), err=stats.error_flags != 0,
                        has_dec=cr.out.has_decision)
            return cr.replace(env_state=es, out=out, phi=phi_next), (tr, info)

        carry, (traj, info) = jax.lax.scan(step, carry, jax.random.split(key, c.num_steps))
        return carry, traj, info

    # ------------------------------------------------------------------ update
    def _loss(self, params, mb, adv_mean, adv_std):
        c = self.cfg
        logp, ent, klu, v = jax.vmap(lambda o, a: P.evaluate(self.model, params, o, a))(mb["obs"], mb["action"])
        m = mb["mask"].astype(F32)
        n = jnp.maximum(m.sum(), 1.0)
        mean = lambda x: jnp.sum(x * m) / n  # noqa: E731
        adv = (mb["adv"] - adv_mean) / (adv_std + 1e-8)
        ratio = jnp.exp(logp - mb["logp"])
        pg = -mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - c.clip_eps, 1 + c.clip_eps) * adv))
        vl = (v - mb["ret"]) ** 2
        if c.vf_clip > 0:
            vc = mb["value"] + jnp.clip(v - mb["value"], -c.vf_clip, c.vf_clip)
            vl = jnp.maximum(vl, (vc - mb["ret"]) ** 2)
        vloss = 0.5 * mean(vl)
        e, k = mean(ent), mean(klu)
        total = pg + c.vf_coef * vloss - c.ent_coef * e + c.klu_coef * k
        approx_kl = mean((ratio - 1) - (logp - mb["logp"]))
        clipfrac = mean((jnp.abs(ratio - 1) > c.clip_eps).astype(F32))
        return total, dict(pg_loss=pg, v_loss=vloss, entropy=e, kl_uniform=k, approx_kl=approx_kl, clipfrac=clipfrac)

    def _train_step(self, ts: TrainState, carry: Carry):
        c = self.cfg
        key, k_roll, k_perm, k_opp = jax.random.split(ts.key, 4)
        carry, traj, info = self._rollout(ts, carry, k_roll)
        last_flat = tmap(lambda x: x.reshape((-1,) + x.shape[2:]), carry.out.obs)
        last_v = jax.vmap(lambda o: P.value_only(self.model, ts.params, o))(last_flat).reshape(self.B, 2)
        adv, ret = gae(traj["reward"], traj["value"], traj["done"], traj["trunc"], traj["v_final"], traj["mask"],
                       last_v, c.gamma, c.gae_lambda)
        m = traj["mask"].astype(F32)
        nm = jnp.maximum(m.sum(), 1.0)
        adv_mean = jnp.sum(adv * m) / nm
        adv_std = jnp.sqrt(jnp.sum(((adv - adv_mean) ** 2) * m) / nm)
        flat = lambda x: x.reshape((-1,) + x.shape[3:])  # noqa: E731  [T,B,2,...] -> [N,...]
        data = dict(obs=tmap(flat, traj["obs"]), action=flat(traj["action"]), logp=flat(traj["logp"]),
                    value=flat(traj["value"]), adv=flat(adv), ret=flat(ret), mask=flat(traj["mask"]))
        N = data["action"].shape[0]
        mbs = N // c.num_minibatches

        def epoch(carry_, k):
            params, opt_state = carry_
            perm = jax.random.permutation(k, N)[: mbs * c.num_minibatches].reshape(c.num_minibatches, mbs)

            def mb_step(c2, idx):
                p, o = c2
                mb = tmap(lambda x: x[idx], data)
                (_, aux), g = jax.value_and_grad(self._loss, has_aux=True)(p, mb, adv_mean, adv_std)
                upd, o = self.opt.update(g, o, p)
                p = optax.apply_updates(p, upd)
                aux["grad_norm"] = optax.global_norm(g)
                return (p, o), aux
            return jax.lax.scan(mb_step, (params, opt_state), perm)
        (params, opt_state), aux = jax.lax.scan(epoch, (ts.params, ts.opt_state),
                                                jax.random.split(k_perm, c.update_epochs))
        metrics = tmap(jnp.mean, aux)
        # value diagnostics on the trainable samples
        v, rt = data["value"], data["ret"]
        mf = data["mask"].astype(F32)
        var_r = jnp.sum(mf * (rt - jnp.sum(mf * rt) / nm) ** 2) / nm
        var_e = jnp.sum(mf * (rt - v - jnp.sum(mf * (rt - v)) / nm) ** 2) / nm
        metrics["explained_var"] = 1.0 - var_e / (var_r + 1e-8)
        metrics["adv_std"] = adv_std
        metrics["trainable_frac"] = m.mean()
        # league bookkeeping: learner results vs each env's opponent
        is_latest = jnp.repeat(carry.opp_slot < 0, self.B // self.G)
        d = info["done"]
        win = (info["learner_r"] > 0) & d
        draw = (info["learner_r"] == 0) & d
        n_ep = d.sum()
        metrics.update(episodes=n_ep, win_rate=win.sum() / jnp.maximum(n_ep, 1),
                       draw_rate=draw.sum() / jnp.maximum(n_ep, 1),
                       win_rate_vs_latest=(win & is_latest).sum() / jnp.maximum((d & is_latest).sum(), 1),
                       win_rate_vs_hof=(win & ~is_latest).sum() / jnp.maximum((d & ~is_latest).sum(), 1),
                       episodes_vs_hof=(d & ~is_latest).sum(),
                       ep_turns=jnp.sum(info["turns"] * d) / jnp.maximum(n_ep, 1),
                       err_episodes=(info["err"] & d).sum(), decision_frac=info["has_dec"].mean(),
                       reward_mean=jnp.sum(traj["reward"] * m) / nm)
        slot_env = jnp.repeat(jnp.maximum(carry.opp_slot, 0), self.B // self.G)
        w_env = (win & ~is_latest).sum(0).astype(F32)
        g_env = (d & ~is_latest).sum(0).astype(F32)
        H = c.hof_size
        hw = ts.hof_wins * c.league_decay + jax.ops.segment_sum(w_env, slot_env, H)
        hg = ts.hof_games * c.league_decay + jax.ops.segment_sum(g_env, slot_env, H)
        upd_n = ts.update + 1
        insert = (upd_n % c.hof_every) == 0
        slot = (upd_n // c.hof_every) % H
        hof = tmap(lambda h, p: jnp.where(insert, h.at[slot].set(p), h), ts.hof, params)
        hof_update = jnp.where(insert, ts.hof_update.at[slot].set(upd_n), ts.hof_update)
        hw = jnp.where(insert, hw.at[slot].set(0.0), hw)
        hg = jnp.where(insert, hg.at[slot].set(0.0), hg)
        ts = TrainState(params=params, opt_state=opt_state, hof=hof, hof_update=hof_update, hof_wins=hw, hof_games=hg,
                        update=upd_n, key=key)
        carry = carry.replace(opp_slot=self._sample_opps(k_opp, ts))
        # Bo1 belief diagnostics: posterior sharpness (max skeleton probability over the opponent's sheet slots;
        # rises as reveals / damage / speed evidence arrive), off-prior and dropped-update rates
        if isinstance(traj["obs"], BO.BObs):
            bel = traj["obs"].bel
            metrics["belief/maxp"] = jnp.mean(jnp.max(bel.p, axis=-1))
            metrics["belief/off_prior"] = jnp.mean(bel.flags[..., 0])
            metrics["belief/overflow"] = jnp.mean(bel.flags[..., 1])
        # action statistics (all decisions of the trainable seats)
        act = traj["action"]
        prev = traj["obs"].meta[..., 0] == 0
        sa = act // P.NA
        sb = act % P.NA
        dm = traj["mask"] & ~prev
        nd = jnp.maximum(dm.sum(), 1)
        for name, f in (("move", lambda s: s < 24), ("mega", lambda s: (s < 24) & (s % 2 == 1)),
                        ("switch", lambda s: (s >= 24) & (s < 28)), ("pass", lambda s: s == 28),
                        ("ally_target", lambda s: (s < 24) & ((s % 6) // 2 == 2))):
            metrics[f"act/{name}"] = ((f(sa) & dm).sum() + (f(sb) & dm).sum()) / (2 * nd)   # fraction of slot actions
        return ts, carry, metrics

    # ------------------------------------------------------------------ evaluation
    def _evaluate(self, params, opp_params, key, opp_kind, n_envs: int, n_steps: int):
        """First-episode results of n_envs battles: learner (sampled actions) vs opp_kind 0 random / 1 heuristic /
        2 policy(opp_params). Seats alternate by env index."""
        k_r, k_s = jax.random.split(key)
        es, out = jax.vmap(self.env.reset)(jax.random.split(k_r, n_envs))
        seat = (jnp.arange(n_envs) % 2).astype(I32)
        bp = self.env.move_bp

        def opp_act(k, o):
            return jax.lax.switch(opp_kind, [lambda: bots.random_bot(k, o), lambda: bots.heuristic_bot(k, o, bp),
                                             lambda: P.act(self.model, opp_params, o, k)[0]])

        def step(c, k):
            es, out, fin, res, turns = c
            k1, k2, k3 = jax.random.split(k, 3)
            o_l = tmap(lambda x: seat_take(x, seat), out.obs)
            o_o = tmap(lambda x: seat_take(x, 1 - seat), out.obs)
            a_l = jax.vmap(lambda o, kk: P.act(self.model, params, o, kk)[0])(o_l, jax.random.split(k1, n_envs))
            a_o = jax.vmap(opp_act)(jax.random.split(k2, n_envs), o_o)
            actions = jnp.where(seat[:, None] == jnp.arange(2)[None, :], a_l[:, None], a_o[:, None])
            es, out2, stats = jax.vmap(self.env.step)(es, actions, jax.random.split(k3, n_envs))
            d = (out2.terminated | out2.truncated) & ~fin
            r = seat_take(out2.reward, seat)
            return (es, out2, fin | d, jnp.where(d, r, res), jnp.where(d, stats.turns.astype(F32), turns)), None
        z = jnp.zeros(n_envs, F32)
        (_, _, fin, res, turns), _ = jax.lax.scan(step, (es, out, jnp.zeros(n_envs, bool), z, z),
                                                  jax.random.split(k_s, n_steps))
        nf = jnp.maximum(fin.sum(), 1)
        return dict(win=((res > 0) & fin).sum() / nf, draw=((res == 0) & fin).sum() / nf, finished=fin.mean(),
                    turns=jnp.sum(turns * fin) / nf, score=jnp.sum(jnp.where(fin, (res + 1) / 2, 0.0)) / nf)
