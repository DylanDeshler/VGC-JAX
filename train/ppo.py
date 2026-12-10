"""PPO self-play core: `train_step` = rollout (env + current policy + league opponents) + GAE + minibatch epochs;
`evaluate` for baseline / rating matches.

Executables (Trainer(split=True), the default): the engine is compiled once, as a batched env step [num_envs] shared by
the rollout and the evaluation (plus one batched reset); the policy, transition-recording, update and evaluation
bookkeeping programs carry no engine, and a host loop dispatches them per env step (arrays stay on device; the
dispatch cost is small next to an engine step). This keeps host compile memory to one engine program: the fused
alternative (split=False: one jitted train_step with a lax.scan rollout, one jitted evaluate) compiles the engine into
each, which peaked at 28.8 GB host RAM on the 30 GB GPU box. Both give identical results.

Layout. B envs, each with a fixed learner seat (alternating 0 / 1 by env index when seat_random, else 0); the other seat
is the opponent. Envs are split into G contiguous groups (num_opp_groups). Each group has a current opponent: the
current policy (probability latest_frac) or a hall-of-fame snapshot (PFSP or uniform over the filled slots of a ring
of hof_size parameter pytrees stacked on device). Opponents are held for a whole battle: a group re-draws its opponent
every swap_every updates (groups staggered), and battles already running keep the previous opponent (each group keeps
cur / prev; an env flag says which its battle uses) until they end; a battle still running at the group's next swap
(longer than swap_every x num_steps env steps) changes opponent and is counted in opp_midbattle_switches. Battles
against the current policy train both seats (train_both_seats); against a snapshot only the learner seat.

Transitions. Every env step both players act; a player's step is a training sample only where it had a real decision
(StepOut.has_decision of the obs it acted on) and its seat is trainable. GAE runs per (env, seat) over that player's own
decision sub-sequence: non-decision steps carry the next decision's value / advantage backwards and accumulate reward,
so lambda-weighting and discounting count decisions, not env steps. Battles span rollouts (the env state is carried
across updates); the rollout end bootstraps from V(last obs). Episode ends cut the recursion; a truncated end (the
turn cap with EngineConfig.turn_cap_outcome == 'truncate': the real game has no turn cap, so the cap is a time limit,
not part of the task) bootstraps from V(final_obs) when bootstrap_truncation.
Reward: StepOut.reward (zero-sum terminal), plus optional potential-based shaping F = gamma Phi(s') - Phi(s) with
Phi = shaping_coef * (own HP-fraction sum - opponent's) / 4 and Phi(terminal) = 0 (off by default).
Loss: clipped surrogate + vf_coef * (optionally clipped) value MSE - ent_coef * entropy + klu_coef * KL(U || pi)
(Jaxcalibur's zero-avoiding regulariser), advantages normalised over the trainable samples of the whole batch.
Epochs: max_epochs passes of minibatch_size-sample minibatches over the rollout batch. Optional target-KL early
stopping (target_kl > 0; Spinning Up's PPO, Stable-Baselines3 / CleanRL `target_kl`): once a minibatch's approx KL
exceeds it, the update's remaining minibatches are skipped. On by default (0.02).
Optimizer: train/muon.py (Muon on the transformer blocks' matrices, AdamW elsewhere; or AdamW everywhere), applied
with a traced learning rate: warm-up for warmup_updates, then constant, or cosine to lr_min_frac over
lr_decay_updates when > 0 (training is open-ended: no fixed horizon). All loss / schedule coefficients live in
TrainState.hp (traced f32 scalars), so train/sweep.py varies them without recompiling.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from vgcjax.battle.state import NE as EV_NE
from vgcjax.env import actions as A

from train import belief_obs as BO, bots, envs as E, muon as MU, policy as P

F32, I32 = jnp.float32, jnp.int32
tmap = jax.tree_util.tree_map

# Episode / behaviour diagnostics (design 13, L8-L12). Metric names are stable (the dashboard reads them); all are
# on-device sums over the finished battles of one rollout, from the learner seat's point of view:
#   end/{none,ko,turn_cap,tie,error}   fraction of finished battles by EpisodeStats.end_reason (vgcjax.battle.state
#                                      END_*; the mock env reports ko / turn_cap)
#   turns/hist                         counts of finished battles per turn bin: [0,2), [2,4), ..., [38,40), [40,inf)
#   margin/hist                        counts per learner-minus-opponent remaining mons, -4 .. +4 (9 bins)
#   margin/winner_left                 mean remaining mons of the winner (decisive battles)
#   ep/mega_rate, ep/mega_rate_opp     fraction of finished battles in which the learner / opponent mega evolved
#   team/{meta,mutated,generated}/episodes, .../win_rate   by the learner team's kind (train/teams.py)
#   entropy_norm                       sum entropy / sum log #legal (1 = uniform over the legal choices)
#   entropy_preview, entropy_battle (+ entropy_norm_preview / entropy_norm_battle)   the team-preview / battle split
#   grad_clip_frac                     fraction of applied minibatches whose gradient norm exceeded max_grad_norm
# Species usage (L11) is accumulated on device in Carry.usage across updates (Trainer.take_usage reads and clears it).
TURN_BIN, TURN_NBINS = 2, 21
END_REASONS = ("none", "ko", "turn_cap", "tie", "error")     # == vgcjax.battle.state END_NONE .. END_ERROR
TEAM_KINDS = ("meta", "mutated", "generated")                 # == train.teams.sample_pair kind 0 / 1 / 2
MARGIN_MAX = 4
PREVIEW_ORDERS = jnp.asarray(A.PREVIEW_ORDERS, I32)

HP_KEYS = ("lr", "aux_lr_mult", "warmup_updates", "lr_decay_updates", "lr_min_frac", "ent_coef", "vf_coef",
           "clip_eps", "klu_coef", "target_kl", "gae_lambda", "ent_floor_preview", "ent_floor_battle", "ent_adapt",
           "ent_coef_max", "ent_coef_preview", "ent_coef_battle", "magnet_coef")
# Magnet KL (magnetic mirror descent, Sokota et al. ICLR 2023; the regularisation behind DeepNash's R-NaD): the loss
# adds magnet_coef x KL(pi || pi_magnet) on the trainable decisions, estimated per sample from the stored action's
# log-probabilities (k3 estimator: (r - 1) - log r, r = pi_magnet(a) / pi(a); a from the rollout policy), with
# pi_magnet's log-prob recorded at rollout time. TrainState.magnet is reset to the current params every
# PPOConfig.magnet_every updates. Self-play steps become regularised best responses: in two-player zero-sum games
# this converges to a regularised equilibrium instead of cycling / collapsing to an exploitable deterministic policy.
# Entropy floor (adaptive per-phase entropy coefficients): the entropy bonus is ent_coef_preview x (team-preview
# entropy) + ent_coef_battle x (battle entropy), both summed over their decisions / all decisions (= the old
# ent_coef x mean entropy when the two are equal). After every update each coefficient moves multiplicatively by
# exp(ent_adapt x (floor - H) / floor), H the phase's normalised entropy (entropy / log #legal, first epoch), clipped
# to [ent_coef, ent_coef_max]: it rises only while H is below its floor and decays back to ent_coef above it.
# ent_floor_* = 0 turns the controller off. The two coefficients are controller state carried in TrainState.hp.


@dataclasses.dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 1024
    num_steps: int = 64
    max_epochs: int = 4
    minibatch_size: int = 4096     # samples (player-steps) per minibatch
    gamma: float = 1.0
    vf_clip: float = 0.0          # > 0: PPO2 value clipping
    shaping_coef: float = 0.0
    bootstrap_truncation: bool = True
    # league
    num_opp_groups: int = 32
    latest_frac: float = 0.5
    hof_size: int = 64
    hof_every: int = 25
    swap_every: int = 4
    league_sampling: str = "pfsp"   # 'uniform' | 'pfsp'
    pfsp_power: float = 1.0
    league_decay: float = 0.99      # EMA decay of the per-slot win / game counts (per update)
    train_both_seats: bool = True
    seat_random: bool = True
    magnet_every: int = 0           # magnet KL: the magnet policy is reset to the current params every N updates (0 = off:
                                    # no extra rollout pass; train/pilot_ppo.py sets 50)


def default_hp(**kw):
    hp = dict(lr=3e-4, aux_lr_mult=1.0, warmup_updates=100.0, lr_decay_updates=0.0, lr_min_frac=0.1, ent_coef=0.01,
              vf_coef=0.5, clip_eps=0.2, klu_coef=0.0, target_kl=0.02, gae_lambda=0.95, ent_floor_preview=0.0,
              ent_floor_battle=0.0, ent_adapt=1.0, ent_coef_max=0.2, ent_coef_preview=-1.0, ent_coef_battle=-1.0, magnet_coef=0.0)
    hp.update(kw)
    for k in ("ent_coef_preview", "ent_coef_battle"):            # controller state starts at the base coefficient
        if hp[k] < 0:
            hp[k] = hp["ent_coef"]
    assert set(hp) == set(HP_KEYS), set(hp) ^ set(HP_KEYS)
    return {k: jnp.asarray(v, F32) for k, v in hp.items()}


def lr_at(hp, update):
    u = jnp.asarray(update, F32)
    warm = jnp.minimum(1.0, (u + 1.0) / jnp.maximum(hp["warmup_updates"], 1.0))
    frac = jnp.clip(u / jnp.maximum(hp["lr_decay_updates"], 1.0), 0.0, 1.0)
    cos = hp["lr_min_frac"] + (1.0 - hp["lr_min_frac"]) * 0.5 * (1.0 + jnp.cos(jnp.pi * frac))
    return hp["lr"] * warm * jnp.where(hp["lr_decay_updates"] > 0, cos, 1.0)


@struct.dataclass
class TrainState:
    params: dict
    opt_state: optax.OptState
    hp: dict               # traced hyperparameters (HP_KEYS)
    hof: dict              # params stacked [H, ...]
    hof_update: jax.Array  # i32[H] update the snapshot was taken at (-1 = empty)
    hof_wins: jax.Array    # f32[H] EMA learner wins vs slot
    hof_games: jax.Array   # f32[H]
    update: jax.Array      # i32
    key: jax.Array
    magnet: dict = None    # magnet KL reference params (HP_KEYS note); None in states built before it existed


@struct.dataclass
class Carry:
    env_state: object
    out: object              # StepOut [B]
    learner_seat: jax.Array  # i32[B]
    opp_cur: jax.Array       # i32[G] current opponent per group (-1 = current policy)
    opp_prev: jax.Array      # i32[G] the previous one (battles started before the last swap)
    uses_prev: jax.Array     # bool[B] this env's battle plays opp_prev
    phi: jax.Array           # f32[B,2]
    usage: dict = None       # species usage sums since the last Trainer.take_usage (usage_sums keys), or None


def pfsp_logits(cfg, hof_wins, hof_games, hof_update, xp=jnp):
    """Hall-of-fame slot logits of the opponent draw (-inf = empty slot); xp = jnp or numpy (host-side diagnostics)."""
    filled = hof_update >= 0
    if cfg.league_sampling == "pfsp":
        wr = (hof_wins + 1.0) / (hof_games + 2.0)
        logits = cfg.pfsp_power * xp.log(xp.clip(1.0 - wr, 1e-3, 1.0))
    else:
        logits = xp.zeros_like(hof_wins)
    return xp.where(filled, logits, -xp.inf)


def pfsp_probs(cfg, hof_wins, hof_games, hof_update, xp=np):
    """P(slot | a snapshot is drawn): the softmax of pfsp_logits (diag league/pfsp_p; latest_frac is drawn first)."""
    lg = pfsp_logits(cfg, hof_wins, hof_games, hof_update, xp)
    e = xp.exp(lg - xp.max(lg))
    return e / xp.sum(e)


def episode_metrics(info, n_bank=0):
    """Per-rollout episode statistics (module header) from the rollout info dict ([T, B] arrays, valid where done).
    n_bank > 0: team kinds decoded from the team ids (bank index + kind * n_bank, train/envs.py)."""
    d = info["done"]
    df = d.astype(F32)
    n = jnp.maximum(df.sum(), 1.0)
    out = {}
    er = info["end_reason"]
    for i, name in enumerate(END_REASONS):
        out[f"end/{name}"] = jnp.sum(df * (er == i)) / n
    tb = jnp.clip(info["turns"].astype(I32) // TURN_BIN, 0, TURN_NBINS - 1)
    out["turns/hist"] = jax.ops.segment_sum(df.reshape(-1), tb.reshape(-1), TURN_NBINS)
    ll, lo = info["left_l"].astype(I32), info["left_o"].astype(I32)
    mb = jnp.clip(ll - lo, -MARGIN_MAX, MARGIN_MAX) + MARGIN_MAX
    out["margin/hist"] = jax.ops.segment_sum(df.reshape(-1), mb.reshape(-1), 2 * MARGIN_MAX + 1)
    win = d & (info["learner_r"] > 0)
    loss = d & (info["learner_r"] < 0)
    out["margin/winner_left"] = (jnp.sum(jnp.where(win, ll, 0) + jnp.where(loss, lo, 0)).astype(F32)
                                 / jnp.maximum((win | loss).sum(), 1))
    out["ep/mega_rate"] = jnp.sum(df * (info["mega_l"] > 0)) / n
    out["ep/mega_rate_opp"] = jnp.sum(df * (info["mega_o"] > 0)) / n
    if n_bank:
        kind = info["team_l"] // n_bank
        for k, name in enumerate(TEAM_KINDS):
            nk = jnp.sum(df * (kind == k))
            out[f"team/{name}/episodes"] = nk
            out[f"team/{name}/win_rate"] = jnp.sum(win & (kind == k)) / jnp.maximum(nk, 1.0)
    return out


def usage_sums(info, bank_sp, n_species):
    """Species usage of the learner's finished battles (L11): bank_sp i32[n_bank, 6] = compact species index per
    sheet slot. Returns team / brought / wins f32[S] (wins: brought in a won battle) and lead-pair counts / wins
    f32[S*S] (unordered pair index min * S + max), plus the battle count."""
    S, N = n_species, bank_sp.shape[0]
    pa = info["pa_l"]
    v = info["done"] & (pa >= 0)
    win = (v & (info["learner_r"] > 0)).astype(F32)
    vf = v.astype(F32)
    sp6 = bank_sp[info["team_l"] % N]                                                  # [T,B,6]
    order = PREVIEW_ORDERS[jnp.clip(pa, 0, PREVIEW_ORDERS.shape[0] - 1)]               # [T,B,4] sheet slots
    sp4 = jnp.take_along_axis(sp6, order, axis=-1)
    seg = lambda w, ids, n: jax.ops.segment_sum(w.reshape(-1), ids.reshape(-1), n)  # noqa: E731
    b4 = lambda w, k: jnp.broadcast_to(w[..., None], w.shape + (k,))  # noqa: E731
    a, b = sp4[..., 0], sp4[..., 1]
    pair = jnp.minimum(a, b) * S + jnp.maximum(a, b)
    return dict(team=seg(b4(vf, 6), sp6, S), brought=seg(b4(vf, 4), sp4, S), wins=seg(b4(win, 4), sp4, S),
                pair_n=seg(vf, pair, S * S), pair_wins=seg(win, pair, S * S), episodes=vf.sum())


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
    def __init__(self, cfg: PPOConfig, env, model: P.Policy, optimizer_kind="muon", max_grad_norm=1.0,
                 muon_momentum=0.95, beta1=0.9, beta2=0.95, weight_decay=0.0, split=True):
        self.cfg, self.env, self.model = cfg, env, model
        assert cfg.num_envs % cfg.num_opp_groups == 0
        self.B, self.G = cfg.num_envs, cfg.num_opp_groups
        self.N = cfg.num_steps * cfg.num_envs * 2
        self.n_mb = max(self.N // cfg.minibatch_size, 1)
        self.mbs = self.N // self.n_mb
        self.opt_kw = dict(max_grad_norm=max_grad_norm, momentum=muon_momentum, b1=beta1, b2=beta2,
                           weight_decay=weight_decay, kind=optimizer_kind)
        self.opt = None
        self.split = split
        # species usage (L11): a compact species index over the team bank (vocab = species occurring in it)
        mix = getattr(env, "mix", None)
        self.n_bank = int(mix.bank.species.shape[0]) if mix is not None else 0
        if mix is not None:
            bsp = np.asarray(mix.bank.species).astype(np.int64)
            self.sp_vocab = np.unique(bsp)                                    # compact index -> species id
            self.bank_sp = jnp.asarray(np.searchsorted(self.sp_vocab, bsp), I32)
        else:
            self.sp_vocab, self.bank_sp = None, None
        if not split:                  # one fused program per call (each carries its own copy of the engine)
            self.train_step = jax.jit(self._train_step, donate_argnums=(0, 1))
            self.evaluate = jax.jit(self._evaluate, static_argnums=(4, 5))
            self.init_carry = jax.jit(self._init_carry)
            return
        # split (default): the engine is compiled once, as one batched env step [B] (and one reset [B]) shared by the
        # rollout and the evaluation; the policy / bookkeeping / update programs carry no engine. Host loop over steps
        # (one dispatch per program per step; arrays stay on device)
        B = self.B
        self._env_step = jax.jit(lambda es, a, k: E.batch_step(env, es, a, jax.random.split(k, B)),
                                 donate_argnums=(0,))
        self._env_reset = jax.jit(lambda k: jax.vmap(env.reset)(jax.random.split(k, B)))
        self._keys = jax.jit(lambda k: (lambda ks: (ks[0], jax.random.split(ks[1], cfg.num_steps), ks[2], ks[3]))(
            jax.random.split(k, 4)))
        self._act = jax.jit(self._act_fn)
        self._post = jax.jit(self._post_fn, donate_argnums=(4,))
        self._update = jax.jit(self._update_fn, donate_argnums=(0, 1))
        self._carry_from = jax.jit(self._carry_from_fn)
        self._eval_act = jax.jit(self._eval_act_fn)
        self._eval_book = jax.jit(self._eval_book_fn)
        self._eval_sum = jax.jit(self._eval_sum_fn)
        self._cap_step = jax.jit(self._cap_step_fn, static_argnums=(2,), donate_argnums=(0,))
        self._buf = None
        self.train_step = self._train_step_split
        self.evaluate = self._evaluate_split
        self.init_carry = self._init_carry_split

    # ------------------------------------------------------------------ init
    def init_state(self, key, sample_obs, hp=None):
        k_p, k_s = jax.random.split(key)
        params = self.model.init(k_p, sample_obs, None)
        if self.opt is None:
            self.opt = MU.make(params, **self.opt_kw)
            self.labels = MU.labels(params) if self.opt_kw["kind"] != "adamw" else tmap(lambda _: "adam", params)
        H = self.cfg.hof_size
        hof = tmap(lambda x: jnp.broadcast_to(x, (H,) + x.shape).copy(), params)
        return TrainState(params=params, opt_state=self.opt.init(params), hp=hp if hp is not None else default_hp(),
                          hof=hof, hof_update=jnp.full(H, -1, I32).at[0].set(0), hof_wins=jnp.zeros(H, F32),
                          hof_games=jnp.zeros(H, F32), update=jnp.zeros((), I32), key=k_s,
                          magnet=tmap(jnp.copy, params))

    def _init_carry(self, key, ts: TrainState):
        k_env, k_opp = jax.random.split(key)
        es, out = jax.vmap(self.env.reset)(jax.random.split(k_env, self.B))
        seat = (jnp.arange(self.B) % 2).astype(I32) if self.cfg.seat_random else jnp.zeros(self.B, I32)
        opp = self._sample_opps(k_opp, ts)
        return Carry(env_state=es, out=out, learner_seat=seat, opp_cur=opp, opp_prev=opp,
                     uses_prev=jnp.zeros(self.B, bool), phi=phi_of(out.shaping, self.cfg.shaping_coef),
                     usage=self.zero_usage())

    def _carry_from_fn(self, es, out, key, ts: TrainState):
        seat = (jnp.arange(self.B) % 2).astype(I32) if self.cfg.seat_random else jnp.zeros(self.B, I32)
        opp = self._sample_opps(key, ts)
        return Carry(env_state=es, out=out, learner_seat=seat, opp_cur=opp, opp_prev=opp,
                     uses_prev=jnp.zeros(self.B, bool), phi=phi_of(out.shaping, self.cfg.shaping_coef),
                     usage=self.zero_usage())

    def _init_carry_split(self, key, ts: TrainState):
        k_env, k_opp = jax.random.split(key)
        es, out = self._env_reset(k_env)
        return self._carry_from(es, out, k_opp, ts)

    def zero_usage(self):
        if self.bank_sp is None:
            return None
        S = len(self.sp_vocab)
        z = lambda n: jnp.zeros(n, F32)  # noqa: E731
        return dict(team=z(S), brought=z(S), wins=z(S), pair_n=z(S * S), pair_wins=z(S * S), episodes=z(()))

    def take_usage(self, carry):
        """(host numpy copy of the species usage sums, carry with them cleared); (None, carry) without a team mix."""
        if carry.usage is None:
            return None, carry
        u = {k: np.asarray(v) for k, v in jax.device_get(carry.usage).items()}
        return u, carry.replace(usage=self.zero_usage())

    def _sample_opps(self, key, ts: TrainState):
        c = self.cfg
        k1, k2 = jax.random.split(key)
        logits = pfsp_logits(c, ts.hof_wins, ts.hof_games, ts.hof_update)
        slots = jax.random.categorical(k1, logits, shape=(self.G,))
        latest = jax.random.uniform(k2, (self.G,)) < c.latest_frac
        return jnp.where(latest, -1, slots).astype(I32)

    def env_opp_slot(self, carry):
        """i32[B] the opponent of each env's current battle (-1 = current policy)."""
        g = jnp.repeat(jnp.arange(self.G), self.B // self.G)
        return jnp.where(carry.uses_prev, carry.opp_prev[g], carry.opp_cur[g])

    # ------------------------------------------------------------------ rollout
    def _policy_both(self, params, obs, key):
        """obs [B,2,...] -> action, logp, value [B,2] under params."""
        flat = tmap(lambda x: x.reshape((-1,) + x.shape[2:]), obs)
        ks = jax.random.split(key, flat.meta.shape[0])
        a, lp, v = jax.vmap(lambda o, k: P.act(self.model, params, o, k))(flat, ks)
        return tuple(x.reshape(self.B, 2) for x in (a, lp, v))

    def _opp_actions(self, ts, carry, obs, key):
        """Snapshot actions at each env's opponent seat [B]: groups vmapped over their gathered cur / prev params."""
        G, Bg = self.G, self.B // self.G
        opp_seat = 1 - carry.learner_seat
        o = tmap(lambda x: seat_take(x, opp_seat).reshape((G, Bg) + x.shape[2:]), obs)
        ks = jax.random.split(key, self.B).reshape(G, Bg, -1)

        def group(p, og, kg):
            return jax.vmap(lambda ob, k: P.act(self.model, p, ob, k)[0])(og, kg)
        a_cur = jax.vmap(group)(tmap(lambda h: h[jnp.maximum(carry.opp_cur, 0)], ts.hof), o, ks).reshape(self.B)
        a_prev = jax.vmap(group)(tmap(lambda h: h[jnp.maximum(carry.opp_prev, 0)], ts.hof), o, ks).reshape(self.B)
        return jnp.where(carry.uses_prev, a_prev, a_cur)

    def _act_fn(self, ts: TrainState, cr: Carry, k):
        """The players' actions for one env step (the scan body's first half). Returns (actions, extras, k_e)."""
        c = self.cfg
        k_c, k_o, k_e = jax.random.split(k, 3)
        own = jnp.arange(2)[None, :] == cr.learner_seat[:, None]                      # [B,2]
        obs = cr.out.obs
        slot = self.env_opp_slot(cr)
        is_latest = slot < 0
        a_c, lp, v = self._policy_both(ts.params, obs, k_c)
        a_o = self._opp_actions(ts, cr, obs, k_o)
        use_snap = ~own & ~is_latest[:, None]
        actions = jnp.where(use_snap, a_o[:, None], a_c)
        trainable_seat = own | (is_latest[:, None] & c.train_both_seats)
        ex = dict(logp=lp, value=v, slot=slot, trainable=trainable_seat)
        if c.magnet_every > 0:
            flat = tmap(lambda x: x.reshape((-1,) + x.shape[2:]), obs)
            lpm = jax.vmap(lambda o, a: P.evaluate(self.model, ts.magnet, o, a)[0])(flat, a_c.reshape(-1))
            ex["logp_magnet"] = lpm.reshape(self.B, 2)
        return actions, ex, k_e

    def _record(self, ts: TrainState, cr: Carry, actions, ex, out, stats):
        """The scan body's second half: (new carry fields, transition, info) after env.step."""
        c = self.cfg
        done = out.terminated | out.truncated
        phi_next = phi_of(out.shaping, c.shaping_coef)
        r = out.reward + jnp.where(done[:, None], 0.0, c.gamma * phi_next) - cr.phi
        if c.bootstrap_truncation:
            ff = tmap(lambda x: x.reshape((-1,) + x.shape[2:]), out.final_obs)
            vf = jax.vmap(lambda o: P.value_only(self.model, ts.params, o))(ff).reshape(self.B, 2)
            vf = jnp.where(out.truncated[:, None], vf, 0.0)
        else:
            vf = jnp.zeros((self.B, 2), F32)
        tr = dict(obs=cr.out.obs, action=actions, logp=ex["logp"], value=ex["value"], reward=r, done=done,
                  trunc=out.truncated, v_final=vf, mask=cr.out.has_decision & ex["trainable"])
        if "logp_magnet" in ex:
            tr["logp_magnet"] = ex["logp_magnet"]
        seat = cr.learner_seat
        mine = lambda x: seat_take(jnp.asarray(x).astype(I32), seat)  # noqa: E731
        theirs = lambda x: seat_take(jnp.asarray(x).astype(I32), 1 - seat)  # noqa: E731
        info = dict(done=done, trunc=out.truncated, learner_r=seat_take(out.reward, seat), slot=ex["slot"],
                    turns=stats.turns.astype(F32), err=stats.error_flags != 0, err_flags=stats.error_flags,
                    has_dec=cr.out.has_decision, end_reason=stats.end_reason.astype(I32),
                    left_l=mine(stats.remaining), left_o=theirs(stats.remaining), mega_l=mine(stats.megas),
                    mega_o=theirs(stats.megas), team_l=mine(stats.team_ids), pa_l=mine(stats.preview_actions))
        return phi_next, done, tr, info

    def _post_fn(self, ts: TrainState, cr: Carry, actions, ex, buf, t, es, out, stats):
        """Write step t's transition into the [T, ...] buffers (donated) and advance the carry."""
        phi_next, done, tr, info = self._record(ts, cr, actions, ex, out, stats)
        buf = tmap(lambda b_, x: b_.at[t].set(x), buf, (tr, info))
        return cr.replace(env_state=es, out=out, phi=phi_next, uses_prev=cr.uses_prev & ~done), buf

    def _new_buf(self, ts, carry):
        if self._buf is None:
            def one(ts_, cr):
                actions, ex, _ = self._act_fn(ts_, cr, jax.random.PRNGKey(0))
                es, out, stats = E.batch_step(self.env, cr.env_state, actions, jax.random.split(
                    jax.random.PRNGKey(0), self.B))
                return self._record(ts_, cr, actions, ex, out, stats)[2:]
            self._buf = jax.eval_shape(one, ts, carry)
        T = self.cfg.num_steps
        return tmap(lambda s: jnp.zeros((T,) + s.shape, s.dtype), self._buf)

    def _train_step_split(self, ts: TrainState, carry: Carry):
        key, step_keys, k_perm, k_opp = self._keys(ts.key)
        usage, carry = carry.usage, carry.replace(usage=None)   # only the update touches the usage sums
        buf = self._new_buf(ts, carry)
        for t in range(self.cfg.num_steps):
            actions, ex, k_e = self._act(ts, carry, step_keys[t])
            out_prev = carry
            es, out, stats = self._env_step(carry.env_state, actions, k_e)
            carry, buf = self._post(ts, out_prev.replace(env_state=None), actions, ex, buf, t, es, out, stats)
        return self._update(ts, carry.replace(usage=usage), buf, key, k_perm, k_opp)

    def _rollout(self, ts: TrainState, carry: Carry, key):
        """The fused rollout: the same two halves (_act_fn, _record) around the env step, in one lax.scan."""
        def step(cr, k):
            actions, ex, k_e = self._act_fn(ts, cr, k)
            es, out, stats = E.batch_step(self.env, cr.env_state, actions, jax.random.split(k_e, self.B))
            phi_next, done, tr, info = self._record(ts, cr, actions, ex, out, stats)
            # a finished battle's replacement plays the group's current opponent
            return cr.replace(env_state=es, out=out, phi=phi_next, uses_prev=cr.uses_prev & ~done), (tr, info)

        carry, (traj, info) = jax.lax.scan(step, carry, jax.random.split(key, self.cfg.num_steps))
        return carry, traj, info

    # ------------------------------------------------------------------ update
    def apply_lr(self, updates, lr, aux_mult):
        return tmap(lambda u, lab: -lr * (aux_mult if lab == "adam" else 1.0) * u, updates, self.labels)

    def _loss(self, params, mb, adv_mean, adv_std, hp):
        c = self.cfg
        logp, ent, klu, v, is_prev, lognl, vlog = jax.vmap(
            lambda o, a: P.evaluate(self.model, params, o, a, with_stats=True))(mb["obs"], mb["action"])
        m = mb["mask"].astype(F32)
        n = jnp.maximum(m.sum(), 1.0)
        mean = lambda x: jnp.sum(x * m) / n  # noqa: E731
        adv = (mb["adv"] - adv_mean) / (adv_std + 1e-8)
        ratio = jnp.exp(logp - mb["logp"])
        eps = hp["clip_eps"]
        pg = -mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - eps, 1 + eps) * adv))
        nb = self.model.value_bins
        if nb:                                                  # HL-Gauss cross-entropy (policy.py VMIN / VMAX)
            tgt = P.hl_gauss_target(mb["ret"], nb)
            vloss = mean(-jnp.sum(tgt * jax.nn.log_softmax(vlog, axis=-1), axis=-1))
        else:
            vl = (v - mb["ret"]) ** 2
            if c.vf_clip > 0:
                vc = mb["value"] + jnp.clip(v - mb["value"], -c.vf_clip, c.vf_clip)
                vl = jnp.maximum(vl, (vc - mb["ret"]) ** 2)
            vloss = 0.5 * mean(vl)
        e, k = mean(ent), mean(klu)
        e_p, e_b = mean(ent * is_prev), mean(ent * ~is_prev)               # e = e_p + e_b
        total = pg + hp["vf_coef"] * vloss - hp["ent_coef_preview"] * e_p - hp["ent_coef_battle"] * e_b + \
            hp["klu_coef"] * k
        if "logp_magnet" in mb:                                 # magnet KL (HP_KEYS note), k3 estimator
            lr_m = jnp.clip(mb["logp_magnet"] - logp, -20.0, 20.0)
            kl_m = mean(jnp.exp(lr_m) - 1.0 - lr_m)
            total = total + hp["magnet_coef"] * kl_m
        else:
            kl_m = jnp.zeros((), F32)
        approx_kl = mean((ratio - 1) - (logp - mb["logp"]))
        clipfrac = mean((jnp.abs(ratio - 1) > eps).astype(F32))
        mp, mbt = m * is_prev, m * ~is_prev     # entropy sums for the normalised / preview / battle split (_update_fn)
        sums = dict(_ent_p=jnp.sum(ent * mp), _ent_b=jnp.sum(ent * mbt), _lognl_p=jnp.sum(lognl * mp),
                    _lognl_b=jnp.sum(lognl * mbt), _n_p=jnp.sum(mp), _n_b=jnp.sum(mbt))
        return total, dict(pg_loss=pg, v_loss=vloss, entropy=e, kl_uniform=k, approx_kl=approx_kl, clipfrac=clipfrac,
                           kl_magnet=kl_m,
                           **sums)

    def _train_step(self, ts: TrainState, carry: Carry):
        key, k_roll, k_perm, k_opp = jax.random.split(ts.key, 4)
        carry, traj, info = self._rollout(ts, carry, k_roll)
        return self._update_fn(ts, carry, (traj, info), key, k_perm, k_opp)

    def _update_fn(self, ts: TrainState, carry: Carry, buf, key, k_perm, k_opp):
        """GAE + minibatch epochs + league / logging bookkeeping on a finished rollout (traj, info) [T, ...]."""
        c, hp = self.cfg, ts.hp
        traj, info = buf
        last_flat = tmap(lambda x: x.reshape((-1,) + x.shape[2:]), carry.out.obs)
        last_v = jax.vmap(lambda o: P.value_only(self.model, ts.params, o))(last_flat).reshape(self.B, 2)
        adv, ret = gae(traj["reward"], traj["value"], traj["done"], traj["trunc"], traj["v_final"], traj["mask"],
                       last_v, c.gamma, hp["gae_lambda"])
        m = traj["mask"].astype(F32)
        nm = jnp.maximum(m.sum(), 1.0)
        adv_mean = jnp.sum(adv * m) / nm
        adv_std = jnp.sqrt(jnp.sum(((adv - adv_mean) ** 2) * m) / nm)
        flat = lambda x: x.reshape((-1,) + x.shape[3:])  # noqa: E731  [T,B,2,...] -> [N,...]
        data = dict(obs=tmap(flat, traj["obs"]), action=flat(traj["action"]), logp=flat(traj["logp"]),
                    value=flat(traj["value"]), adv=flat(adv), ret=flat(ret), mask=flat(traj["mask"]))
        if "logp_magnet" in traj:
            data["logp_magnet"] = flat(traj["logp_magnet"])
        N, nmb, mbs = self.N, self.n_mb, self.mbs
        lr = lr_at(hp, ts.update)

        def epoch(carry_, k):
            def mb_step(c2, idx):
                p, o, stop, n_used = c2

                def compute(p, o):
                    mb = tmap(lambda x: x[idx], data)
                    (_, aux), g = jax.value_and_grad(self._loss, has_aux=True)(p, mb, adv_mean, adv_std, hp)
                    gn = optax.global_norm(g)
                    gfin = jnp.isfinite(gn)                        # a non-finite gradient: skip, don't apply
                    upd, o2 = self.opt.update(g, o, p)
                    p2 = optax.apply_updates(p, self.apply_lr(upd, lr, hp["aux_lr_mult"]))
                    p2 = tmap(lambda a, b: jnp.where(gfin, b, a), p, p2)
                    o2 = tmap(lambda a, b: jnp.where(gfin, b, a), o, o2)
                    aux["grad_norm"] = jnp.where(gfin, gn, 0.0)
                    aux["skipped_nonfinite_grad"] = (~gfin).astype(F32)
                    mgn = self.opt_kw["max_grad_norm"]
                    aux["_clipped"] = (gfin & (gn > mgn) if mgn > 0 else jnp.zeros((), bool)).astype(F32)
                    aux["_used"] = jnp.ones((), F32)
                    return p2, o2, aux

                # target-KL early stop really skips the minibatch (a lax.cond outside any vmap runs one branch):
                # computing the gradient and discarding it cost ~half of the update at 1.6-2.2 of 4 epochs used
                shape = jax.eval_shape(compute, p, o)[2]
                skip = lambda p, o: (p, o, tmap(lambda s: jnp.zeros(s.shape, s.dtype), shape))  # noqa: E731
                p, o, aux = jax.lax.cond(stop, skip, compute, p, o)
                n_used = n_used + (~stop).astype(F32)
                stop = stop | ((hp["target_kl"] > 0) & (aux["approx_kl"] > hp["target_kl"]))
                return (p, o, stop, n_used), aux
            perm = jax.random.permutation(k, N)[: mbs * nmb].reshape(nmb, mbs)
            return jax.lax.scan(mb_step, carry_, perm)
        init = (ts.params, ts.opt_state, jnp.zeros((), bool), jnp.zeros((), F32))
        (params, opt_state, _, n_used), aux = jax.lax.scan(epoch, init, jax.random.split(k_perm, c.max_epochs))
        priv = {k: aux.pop(k) for k in [k for k in aux if k.startswith("_")]}
        used = priv["_used"]                                       # [epochs, nmb]: skipped minibatches are zeros
        metrics = tmap(lambda x: jnp.sum(x * used) / jnp.maximum(used.sum(), 1.0), aux)
        metrics["epochs_used"] = n_used / nmb
        metrics["grad_clip_frac"] = priv["_clipped"].sum() / jnp.maximum(priv["_used"].sum(), 1.0)
        # entropy split over the first epoch (every sample once; later epochs repeat them)
        e0 = {k: v[0].sum() for k, v in priv.items()}
        dv = lambda a, b: a / jnp.maximum(b, 1e-6)  # noqa: E731
        metrics["entropy_preview"] = dv(e0["_ent_p"], e0["_n_p"])
        metrics["entropy_battle"] = dv(e0["_ent_b"], e0["_n_b"])
        metrics["entropy_norm"] = dv(e0["_ent_p"] + e0["_ent_b"], e0["_lognl_p"] + e0["_lognl_b"])
        metrics["entropy_norm_preview"] = dv(e0["_ent_p"], e0["_lognl_p"])
        metrics["entropy_norm_battle"] = dv(e0["_ent_b"], e0["_lognl_b"])
        # entropy floor controller (HP_KEYS note): next update's per-phase coefficients
        for ph, h in (("preview", metrics["entropy_norm_preview"]), ("battle", metrics["entropy_norm_battle"])):
            fl, cur = hp[f"ent_floor_{ph}"], hp[f"ent_coef_{ph}"]
            step = jnp.exp(hp["ent_adapt"] * (fl - h) / jnp.maximum(fl, 1e-6))
            nxt = jnp.clip(cur * step, hp["ent_coef"], jnp.maximum(hp["ent_coef_max"], hp["ent_coef"]))
            n_ph = e0["_n_p"] if ph == "preview" else e0["_n_b"]
            hp = dict(hp, **{f"ent_coef_{ph}": jnp.where((fl > 0) & (n_ph > 0), nxt, cur)})
            metrics[f"ent_coef_{ph}"] = cur
        # non-finite diagnostics (where a NaN enters: env / belief features, rollout values, rewards, params)
        nf = lambda x: jnp.sum(~jnp.isfinite(x)).astype(F32)  # noqa: E731
        metrics["nonfinite/value"] = nf(traj["value"])
        metrics["nonfinite/logp"] = nf(traj["logp"])
        metrics["nonfinite/reward"] = nf(traj["reward"])
        metrics["nonfinite/v_final"] = nf(traj["v_final"])
        metrics["nonfinite/adv"] = nf(jnp.where(traj["mask"], adv, 0.0))
        metrics["nonfinite/params"] = sum(nf(x) for x in jax.tree_util.tree_leaves(params))
        metrics["skipped_nonfinite_grad"] = jnp.sum(aux["skipped_nonfinite_grad"])
        from vgcjax.battle import errors as EB                         # engine error bits at episode ends
        fl = info["err_flags"].astype(jnp.uint32)
        for name in ("ILLEGAL_ACTION", "UNSUPPORTED_EFFECT", "OVERFLOW_BLOCK_A", "OVERFLOW_BLOCK_B", "OVERFLOW_QUEUE",
                     "OVERFLOW_HOOK", "INVARIANT", "OVERFLOW_FAINT_QUEUE", "OVERFLOW_ATTACKED_BY", "OVERFLOW_EVENTS",
                     "OVERFLOW_RESIDUAL", "TURN_CAP"):
            bit = getattr(EB, "ERR_" + name, 0)
            if bit:
                metrics[f"err/{name.lower()}"] = jnp.sum(info["done"] & ((fl & jnp.uint32(bit)) != 0)).astype(F32)
        metrics["lr"] = lr
        # value diagnostics on the trainable samples
        v, rt = data["value"], data["ret"]
        mf = data["mask"].astype(F32)
        var_r = jnp.sum(mf * (rt - jnp.sum(mf * rt) / nm) ** 2) / nm
        var_e = jnp.sum(mf * (rt - v - jnp.sum(mf * (rt - v)) / nm) ** 2) / nm
        metrics["explained_var"] = 1.0 - var_e / (var_r + 1e-8)
        metrics["adv_std"] = adv_std
        metrics["trainable_frac"] = m.mean()
        # league bookkeeping: learner results vs each battle's opponent
        d = info["done"]
        is_latest = info["slot"] < 0
        win = (info["learner_r"] > 0) & d
        draw = (info["learner_r"] == 0) & d
        n_ep = d.sum()
        metrics.update(episodes=n_ep, win_rate=win.sum() / jnp.maximum(n_ep, 1),
                       draw_rate=draw.sum() / jnp.maximum(n_ep, 1),
                       trunc_rate=(info["trunc"] & d).sum() / jnp.maximum(n_ep, 1),
                       win_rate_vs_latest=(win & is_latest).sum() / jnp.maximum((d & is_latest).sum(), 1),
                       win_rate_vs_hof=(win & ~is_latest).sum() / jnp.maximum((d & ~is_latest).sum(), 1),
                       episodes_vs_hof=(d & ~is_latest).sum(),
                       ep_turns=jnp.sum(info["turns"] * d) / jnp.maximum(n_ep, 1),
                       err_episodes=(info["err"] & d).sum(), decision_frac=info["has_dec"].mean(),
                       reward_mean=jnp.sum(traj["reward"] * m) / nm)
        H = c.hof_size
        sl = jnp.maximum(info["slot"], 0).reshape(-1)
        hw = ts.hof_wins * c.league_decay + jax.ops.segment_sum((win & ~is_latest).reshape(-1).astype(F32), sl, H)
        hg = ts.hof_games * c.league_decay + jax.ops.segment_sum((d & ~is_latest).reshape(-1).astype(F32), sl, H)
        upd_n = ts.update + 1
        insert = (upd_n % c.hof_every) == 0
        slot = (upd_n // c.hof_every) % H
        hof = tmap(lambda h, p: jnp.where(insert, h.at[slot].set(p), h), ts.hof, params)
        hof_update = jnp.where(insert, ts.hof_update.at[slot].set(upd_n), ts.hof_update)
        hw = jnp.where(insert, hw.at[slot].set(0.0), hw)
        hg = jnp.where(insert, hg.at[slot].set(0.0), hg)
        magnet = ts.magnet
        if c.magnet_every > 0:                                  # reset the magnet to the new params every N updates
            reset = (upd_n % c.magnet_every) == 0
            magnet = tmap(lambda m, p: jnp.where(reset, p, m), ts.magnet, params)
        ts = TrainState(params=params, opt_state=opt_state, hp=hp, hof=hof, hof_update=hof_update, hof_wins=hw,
                        hof_games=hg, update=upd_n, key=key, magnet=magnet)
        # opponent swaps: group g re-draws every swap_every updates (staggered); its running battles keep the old one
        swap = (jnp.arange(self.G) % c.swap_every) == (upd_n % c.swap_every)
        new = self._sample_opps(k_opp, ts)
        genv = jnp.repeat(jnp.arange(self.G), self.B // self.G)
        started = carry.out.obs.meta[:, 0, 0] != 0                       # past team preview
        midswitch = (swap[genv] & carry.uses_prev & started).sum()       # battles outliving two swaps
        carry = carry.replace(opp_prev=jnp.where(swap, carry.opp_cur, carry.opp_prev),
                              opp_cur=jnp.where(swap, new, carry.opp_cur),
                              uses_prev=jnp.where(swap[genv], started, carry.uses_prev))
        metrics["opp_midbattle_switches"] = midswitch
        metrics.update(episode_metrics(info, self.n_bank))
        if carry.usage is not None:
            carry = carry.replace(usage=tmap(jnp.add, carry.usage, usage_sums(info, self.bank_sp, len(self.sp_vocab))))
        # Bo1 belief diagnostics: posterior sharpness (max skeleton probability over the opponent's sheet slots;
        # rises as reveals / damage / speed evidence arrive), off-prior and dropped-update rates
        if isinstance(traj["obs"], BO.BObs):
            bel = traj["obs"].bel
            metrics["belief/maxp"] = jnp.mean(jnp.max(bel.p, axis=-1))
            metrics["belief/off_prior"] = jnp.mean(bel.flags[..., 0])
            metrics["belief/overflow"] = jnp.mean(bel.flags[..., 1])
            metrics["belief/nonfinite"] = jnp.mean(bel.flags[..., 2])
        # action statistics (all decisions of the trainable seats). A slot whose only legal action is pass (empty /
        # fainted / commanding slot, or the slot that stays in during a switch phase: battle/requests.py) is a forced
        # pass, counted on its own; the move / mega / switch / ally_target mix is over the slots with a real choice.
        act = traj["action"]
        prev = traj["obs"].meta[..., 0] == 0
        dm = traj["mask"] & ~prev
        ms = traj["obs"].masks_slot                                         # [T, B, 2 seats, 2 slots, NA]
        forced = ms[..., 28] & (ms.sum(-1) == 1)
        slots = jnp.stack([act // P.NA, act % P.NA], -1)                    # [T, B, 2, 2]
        dms = dm[..., None]
        free = dms & ~forced
        nf = jnp.maximum(free.sum(), 1)
        metrics["act/forced_pass"] = (dms & forced).sum() / jnp.maximum(dms.sum(), 1)
        for name, f in (("move", lambda s: s < 24), ("mega", lambda s: (s < 24) & (s % 2 == 1)),
                        ("switch", lambda s: (s >= 24) & (s < 28)), ("pass", lambda s: s == 28),
                        ("ally_target", lambda s: (s < 24) & ((s % 6) // 2 == 2))):
            metrics[f"act/{name}"] = (f(slots) & free).sum() / nf             # fraction of chosen slot actions
        # voluntary switching: slots in a move request (a move is legal) that could also switch out; replacements
        # after a faint / U-turn (switch requests, no move legal) are excluded
        can_sw = dms & ms[..., :24].any(-1) & ms[..., 24:28].any(-1)
        n_sw = jnp.maximum(can_sw.sum(), 1)
        metrics["act/switch_voluntary"] = (((slots >= 24) & (slots < 28)) & can_sw).sum() / n_sw
        metrics["act/switch_available"] = can_sw.sum() / jnp.maximum((dms & ms[..., :24].any(-1)).sum(), 1)
        return ts, carry, metrics

    # ------------------------------------------------------------------ evaluation
    def _opp_act_fn(self, opp_params, opp_kind, k, o):
        bp = self.env.move_bp
        return jax.lax.switch(opp_kind, [lambda: bots.random_bot(k, o), lambda: bots.heuristic_bot(k, o, bp),
                                         lambda: P.act(self.model, opp_params, o, k)[0]])

    def _eval_act_fn(self, params, opp_params, opp_kind, obs, k):
        n = self.B
        seat = (jnp.arange(n) % 2).astype(I32)
        k1, k2, k3 = jax.random.split(k, 3)
        o_l = tmap(lambda x: seat_take(x, seat), obs)
        o_o = tmap(lambda x: seat_take(x, 1 - seat), obs)
        a_l = jax.vmap(lambda o, kk: P.act(self.model, params, o, kk)[0])(o_l, jax.random.split(k1, n))
        a_o = jax.vmap(lambda kk, o: self._opp_act_fn(opp_params, opp_kind, kk, o))(jax.random.split(k2, n), o_o)
        return jnp.where(seat[:, None] == jnp.arange(2)[None, :], a_l[:, None], a_o[:, None]), k3

    def _eval_book_fn(self, fin, res, turns, out2, stats):
        seat = (jnp.arange(self.B) % 2).astype(I32)
        d = (out2.terminated | out2.truncated) & ~fin
        r = seat_take(out2.reward, seat)
        return fin | d, jnp.where(d, r, res), jnp.where(d, stats.turns.astype(F32), turns)

    def _eval_sum_fn(self, fin, res, turns):
        nf = jnp.maximum(fin.sum(), 1)
        return dict(win=((res > 0) & fin).sum() / nf, draw=((res == 0) & fin).sum() / nf, finished=fin.mean(),
                    turns=jnp.sum(turns * fin) / nf, score=jnp.sum(jnp.where(fin, (res + 1) / 2, 0.0)) / nf)

    def _evaluate_split(self, params, opp_params, key, opp_kind, n_envs: int, n_steps: int):
        """As _evaluate, on the shared batched env step: num_envs battles (n_envs is ignored; the engine program is
        compiled for one batch size); stops early once every battle has finished (checked every 8 steps)."""
        return self._eval_loop(params, opp_params, key, opp_kind, n_steps, None)[0]

    def evaluate_capture(self, params, opp_params, key, opp_kind, n_envs: int, n_steps: int, cap_idx):
        """evaluate + replay capture of the battles in envs cap_idx (int array [K], K static per compile: pad with
        repeats and drop them on the host). Returns (summary, capture) with capture a dict of numpy arrays
        (see _cap_step_fn; [n_used_steps, K, ...]) plus the RNG keys / env indices needed to re-simulate. Split mode
        only: the fused evaluate (split=False) returns (summary, None)."""
        if not self.split:
            return self.evaluate(params, opp_params, key, opp_kind, n_envs, n_steps), None
        return self._eval_loop(params, opp_params, key, opp_kind, n_steps, np.asarray(cap_idx, np.int32))

    def _eval_loop(self, params, opp_params, key, opp_kind, n_steps, cap_idx):
        k_r, k_s = jax.random.split(key)
        es, out = self._env_reset(k_r)
        z = jnp.zeros(self.B, F32)
        fin, res, turns = jnp.zeros(self.B, bool), z, z
        step_keys = jax.random.split(k_s, n_steps)
        cap = None
        if cap_idx is not None:
            opp_policy = int(jax.device_get(opp_kind)) == 2
            idx = jnp.asarray(cap_idx)
            args = (params, opp_params, opp_policy, idx, out, out.has_decision, jnp.zeros((self.B, 2), I32))
            cap = self._cap_buffers(n_steps, args)
        n_used = 0
        for i in range(n_steps):
            actions, k3 = self._eval_act(params, opp_params, opp_kind, out.obs, step_keys[i])
            out_pre = out
            es, out, stats = self._env_step(es, actions, k3)
            if cap is not None:
                cap = self._cap_step(cap, jnp.asarray(i, I32), opp_policy, params, opp_params, idx, out_pre, actions,
                                     out, stats)
            fin, res, turns = self._eval_book(fin, res, turns, out, stats)
            n_used = i + 1
            if i % 8 == 7 and bool(jax.device_get(fin.all())):
                break
        summary = self._eval_sum(fin, res, turns)
        if cap is None:
            return summary, None
        host = jax.device_get(cap)                                  # the one host transfer of the capture
        steps = tmap(lambda x: x[:n_used], host["steps"])
        rep = dict(steps=steps, fin_obs=host["fin_obs"], done_step=host["done_step"], env_idx=np.asarray(cap_idx),
                   num_envs=self.B, opp_policy=opp_policy, n_steps=n_used, key=np.asarray(key), reset_key=np.asarray(k_r),
                   step_keys=np.asarray(step_keys[:n_used]))
        return summary, rep

    # ------------------------------------------------------------------ replay capture (split evaluation only)
    # Per env step, for the K captured envs (device buffers [n_steps, K, ...], written in place by one jitted program
    # per step and fetched once at the end): the pre-step obs of both seats (the obs the actions were chosen at),
    # has_decision, actions, the step's reward / done / truncation / turn / end reason / winner / error flags /
    # remaining mons / HP-fraction sums / team ids, the PublicEvents written by the step (envs.StepStats ev_rec / ev_n;
    # absent for envs without them), and P.introspect for the learner seat (env index % 2) and, against a policy
    # opponent, for the opponent seat. Plus each env's obs at the end of its first battle (fin_obs) and the step it
    # ended at (done_step, -1 = unfinished). Later battles of an env (after its auto-reset) are recorded too and
    # dropped on the host (train/replays.py keeps the first battle, like the evaluation's results).
    def _cap_slice(self, params, opp_params, opp_policy, idx, out_pre, has_dec, actions, out2=None, stats=None):
        o = tmap(lambda x: x[idx], out_pre.obs)                                    # [K, 2, ...]
        seat = (idx % 2).astype(I32)
        act = actions[idx]
        o_l, o_o = tmap(lambda x: seat_take(x, seat), o), tmap(lambda x: seat_take(x, 1 - seat), o)
        a_l, a_o = seat_take(act, seat), seat_take(act, 1 - seat)
        intro = lambda pp, ob, a: jax.vmap(lambda x, y: P.introspect(self.model, pp, x, y))(ob, a)  # noqa: E731
        rec = dict(obs=o, has_dec=has_dec[idx], action=act, intro_l=intro(params, o_l, a_l))
        if opp_policy:
            rec["intro_o"] = intro(opp_params, o_o, a_o)
        if out2 is None:                                                           # shapes only (_cap_buffers)
            K = idx.shape[0]
            out2 = out_pre
            zK = jnp.zeros(K, I32)
            rec.update(reward=jnp.zeros((K, 2), F32), done=jnp.zeros(K, bool), trunc=jnp.zeros(K, bool), turn=zK,
                       end_reason=zK, winner=zK, err=jnp.zeros(K, jnp.uint32), remaining=jnp.zeros((K, 2), I32),
                       hp_frac=jnp.zeros((K, 2), F32), team_ids=jnp.zeros((K, 2), I32))
            ev = getattr(self, "_ev_shape", None)
            if ev is not None:
                rec.update(ev_rec=jnp.zeros((K,) + ev, jnp.int16), ev_n=zK)
            return rec
        rec.update(reward=out2.reward[idx], done=(out2.terminated | out2.truncated)[idx], trunc=out2.truncated[idx],
                   turn=stats.turns[idx].astype(I32), end_reason=stats.end_reason[idx].astype(I32),
                   winner=stats.winner[idx].astype(I32), err=stats.error_flags[idx].astype(jnp.uint32),
                   remaining=stats.remaining[idx].astype(I32), hp_frac=stats.hp_frac[idx].astype(F32),
                   team_ids=stats.team_ids[idx].astype(I32))
        if getattr(stats, "ev_rec", None) is not None:
            rec.update(ev_rec=stats.ev_rec[idx].astype(jnp.int16), ev_n=stats.ev_n[idx].astype(I32))
        return rec

    def _cap_buffers(self, n_steps, args):
        """Zero device buffers for a capture of n_steps steps (shapes from jax.eval_shape: nothing compiles)."""
        params, opp_params, opp_policy, idx, out, has_dec, actions = args
        self._ev_shape = (EV_NE, 8) if getattr(self.env, "step_events", False) else None   # envs.StepStats
        sl = jax.eval_shape(lambda p, q, i, o, h, a: self._cap_slice(p, q, opp_policy, i, o, h, a), params,
                            opp_params, idx, out, has_dec, actions)
        K = idx.shape[0]
        fin = jax.eval_shape(lambda o: tmap(lambda x: x[idx], o), out.obs)
        return dict(steps=tmap(lambda x: jnp.zeros((n_steps,) + x.shape, x.dtype), sl),
                    fin_obs=tmap(lambda x: jnp.zeros(x.shape, x.dtype), fin), done_step=jnp.full(K, -1, I32))

    def _cap_step_fn(self, buf, i, opp_policy, params, opp_params, idx, out_pre, actions, out2, stats):
        rec = self._cap_slice(params, opp_params, opp_policy, idx, out_pre, out_pre.has_decision, actions, out2, stats)
        steps = tmap(lambda b, x: jax.lax.dynamic_update_index_in_dim(b, x.astype(b.dtype), i, 0), buf["steps"], rec)
        new = rec["done"] & (buf["done_step"] < 0)
        fin = tmap(lambda b, x: jnp.where(new.reshape((-1,) + (1,) * (b.ndim - 1)), x[idx], b), buf["fin_obs"],
                   out2.final_obs)
        return dict(steps=steps, fin_obs=fin, done_step=jnp.where(new, i, buf["done_step"]))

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
            es, out2, stats = E.batch_step(self.env, es, actions, jax.random.split(k3, n_envs))
            d = (out2.terminated | out2.truncated) & ~fin
            r = seat_take(out2.reward, seat)
            return (es, out2, fin | d, jnp.where(d, r, res), jnp.where(d, stats.turns.astype(F32), turns)), None
        z = jnp.zeros(n_envs, F32)
        (_, _, fin, res, turns), _ = jax.lax.scan(step, (es, out, jnp.zeros(n_envs, bool), z, z),
                                                  jax.random.split(k_s, n_steps))
        nf = jnp.maximum(fin.sum(), 1)
        return dict(win=((res > 0) & fin).sum() / nf, draw=((res == 0) & fin).sum() / nf, finished=fin.mean(),
                    turns=jnp.sum(turns * fin) / nf, score=jnp.sum(jnp.where(fin, (res + 1) / 2, 0.0)) / nf)
