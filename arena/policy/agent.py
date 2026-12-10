"""The policy side of the arena client: a checkpoint (or a random init) of train/policy.py, jitted at batch 1 on CPU.

    agent = PolicyAgent.load("runs/pilot/ppo", update=5000)      # params_5000.msgpack + config.json
    agent = PolicyAgent.load("runs/pilot/ppo")                   # latest params_*.msgpack (run dir or its elo/
                                                                 # snapshots; else ckpt.msgpack)
    agent = PolicyAgent.random(d_model=64, depth=2, n_heads=4, bo1=True, seed=0)

The model is rebuilt from the run's config.json (d_model / depth / n_heads / mlp_ratio / vocab_headroom / bo1 / priors /
max_turns / stage) as train/pilot_ppo.py builds it; params come from params_<u>.msgpack (TrainState.params) or the
`ts.params` of ckpt.msgpack. The engine config the observation is built with: EngineConfig(stage, max_turns,
closed_sheets=bo1, events=True), the training env's.

Bo1 checkpoints (use_belief) read a BeliefObs (train/belief_obs.py) of the opponent's sheet. The client keeps the
belief of vgcjax/agent/belief.py, starts it from the set priors and, at every decision point (each |request|, wait
included: a training decision state either way), runs the trainer's own update vgcjax/agent/tracker.py belief_step
(arena/policy/belief.py: fast=True, fallback=False and the run's belief_taken / belief_dealt / belief_speed budgets,
as train/envs.py RealEnv) on the public boards the tracker rebuilds (Tracker.board) and the PublicEvents in
between: reveals plus the damage-taken / damage-dealt / speed-order likelihoods. belief="reveals" keeps the earlier
reveals-only update (vgcjax/agent/tracker.py _apply_reveals).

Compiled: observe(), the reveal fold, belief_step (fastcalc's event chain + action speed + the belief maths, about
30 s and 4 GB on CPU: arena/tools/probe_belief_compile.py) and the policy forward pass; never the engine step.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _jax():
    import jax
    return jax


class PolicyAgent:
    def __init__(self, model, params, config: dict, name: str, greedy: bool = False, seed: int = 0,
                 belief: str = "full"):
        import jax
        import jax.numpy as jnp
        from train import policy as P
        from vgcjax.config import EngineConfig
        from vgcjax.env import obs as O
        self.model, self.params, self.config, self.name = model, params, config, name
        self.bo1 = bool(config.get("bo1", True))
        self.cfg = EngineConfig(stage=config.get("stage", "impl"), max_turns=int(config.get("max_turns", 40)),
                                closed_sheets=self.bo1, events=True)
        self.cfg_open = self.cfg.replace(closed_sheets=False)
        self.greedy = greedy
        self.key = jax.random.PRNGKey(seed)
        self.pri = None
        if model.use_belief:
            from vgcjax.agent import belief as BL
            path = config.get("priors", "data/priors/set_priors_bo1.npz")
            self.pri = BL.load_priors(path if os.path.isabs(path) else os.path.join(ROOT, path))
        cfg, cfg_open = self.cfg, self.cfg_open
        self._obs = jax.jit(lambda st, p, mk: O.observe(st, p, cfg, mk))
        self._obs_open = jax.jit(lambda st, p, mk: O.observe(st, p, cfg_open, mk))
        self._act = jax.jit(lambda params, ob, key: P.act(model, params, ob, key, greedy=greedy))
        if self.pri is not None:
            from train import belief_obs as BO
            from vgcjax.agent import belief as BL
            from vgcjax.agent import tracker as TR
            pri = self.pri
            self._bel_init = jax.jit(lambda sp: BL.init(pri, sp))
            self._bel_reveal = jax.jit(lambda b, rv0, rv1, o: TR._apply_reveals(b, pri, rv0, rv1, o))
            self._bel_obs = jax.jit(lambda b: BO.belief_obs(b, pri))
        self.belief = belief if self.pri is not None else "none"
        if self.belief == "full":
            from arena.policy import belief as AB
            self._bel_step = jax.jit(AB.belief_step_fn(
                n_taken=int(config.get("belief_taken", 1)), n_dealt=int(config.get("belief_dealt", 1)),
                n_speed=int(config.get("belief_speed", 1)), pri=self.pri, cfg=self.cfg))
        self.jnp = jnp

    # ------------------------------------------------------------------ construction
    @staticmethod
    def build_model(config: dict):
        from train import policy as P
        return P.Policy(d_model=int(config["d_model"]), depth=int(config["depth"]), n_heads=int(config["n_heads"]),
                        mlp_ratio=float(config.get("mlp_ratio", 4.0)), use_belief=bool(config.get("bo1", True)),
                        vocab_headroom=float(config.get("vocab_headroom", 1.5)), dtype="float32",
                        value_bins=int(config.get("value_bins", 0)),
                        use_knowledge=bool(config.get("use_knowledge", False)))

    @staticmethod
    def sample_obs(config: dict):
        """Zero Obs (or BObs) with the real engine's observation shapes (eval_shape of observe; no engine step)."""
        import jax
        import jax.numpy as jnp
        from vgcjax.battle import state as S
        from vgcjax.config import EngineConfig
        from vgcjax.env import obs as O
        bo1 = bool(config.get("bo1", True))
        cfg = EngineConfig(stage=config.get("stage", "impl"), max_turns=int(config.get("max_turns", 40)),
                           closed_sheets=bo1, events=True)
        team = S.Team(species=jnp.zeros((2, 6), jnp.int16), item=jnp.zeros((2, 6), jnp.int16),
                      ability=jnp.zeros((2, 6), jnp.int16), nature=jnp.zeros((2, 6), jnp.int8),
                      gender=jnp.zeros((2, 6), jnp.int8), moves=jnp.zeros((2, 6, 4), jnp.int16),
                      sp=jnp.zeros((2, 6, 6), jnp.int8))
        mk = dict(slot=jnp.zeros((2, 2, 29), bool), pair_ok=jnp.zeros((2, 29, 29), bool),
                  preview=jnp.zeros((2, 360), bool))
        shp = jax.eval_shape(lambda: O.observe(S.empty_state(team), 0, cfg, mk))
        ob = jax.tree_util.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), shp)
        if not bo1:
            return ob
        from train import belief_obs as BO
        from vgcjax.agent import belief as BL
        path = config.get("priors", "data/priors/set_priors_bo1.npz")
        pri = BL.load_priors(path if os.path.isabs(path) else os.path.join(ROOT, path))
        return BO.BObs(obs=ob, bel=BO.prior_obs(pri, jnp.zeros(6, jnp.int32)))

    @classmethod
    def random(cls, d_model=64, depth=2, n_heads=4, bo1=True, seed=0, greedy=False, name=None, belief="full", **kw):
        import jax
        config = dict(d_model=d_model, depth=depth, n_heads=n_heads, bo1=bo1, stage="impl", max_turns=40,
                      mlp_ratio=4.0, vocab_headroom=1.5, priors="data/priors/set_priors_bo1.npz", **kw)
        model = cls.build_model(config)
        params = model.init(jax.random.PRNGKey(seed), cls.sample_obs(config))
        return cls(model, params, config, name or f"ckpt:random-d{d_model}x{depth}-s{seed}", greedy=greedy, seed=seed,
                   belief=belief)

    @classmethod
    def load(cls, run_dir: str, update: int | None = None, params_path: str | None = None, greedy=False, seed=0,
             name=None, belief="full"):
        import jax
        from flax import serialization
        config = json.load(open(os.path.join(run_dir, "config.json")))
        model = cls.build_model(config)
        template = model.init(jax.random.PRNGKey(0), cls.sample_obs(config))
        if params_path is None:
            # params_<u>.msgpack of the run (keep_ckpt_every) or of its Elo book (every eval: {run}/elo/)
            if update is not None:
                params_path = os.path.join(run_dir, f"params_{update}.msgpack")
                if not os.path.exists(params_path):
                    params_path = os.path.join(run_dir, "elo", f"params_{update}.msgpack")
            else:
                cands = sorted(glob.glob(os.path.join(run_dir, "params_*.msgpack"))
                               + glob.glob(os.path.join(run_dir, "elo", "params_*.msgpack")),
                               key=lambda p: int(re.findall(r"params_(\d+)", p)[0]))
                params_path = cands[-1] if cands else os.path.join(run_dir, "ckpt.msgpack")
        raw = serialization.msgpack_restore(open(params_path, "rb").read())
        if "ts" in raw:                                         # full train state: {'ts': TrainState, ...}
            raw = raw["ts"]["params"]
        params = serialization.from_state_dict(template, raw)
        m = re.findall(r"params_(\d+)", os.path.basename(params_path))
        u = m[0] if m else (str(update) if update is not None else "last")
        run = os.path.basename(os.path.normpath(run_dir))
        return cls(model, params, config, name or f"ckpt:{run}/{u}", greedy=greedy, seed=seed, belief=belief)

    # ------------------------------------------------------------------ playing
    def new_battle(self) -> dict:
        return {"bel": None, "rv": None, "stats": []}

    def attach(self, trk):
        """Before the tracker is fed: with belief="full" it keeps a public board at every request (Tracker.board)."""
        trk.keep_boards = self.belief == "full"

    def update_belief(self, trk, game: dict):
        """Fold every decision point the tracker recorded since the last call into game["bel"] (belief="full"), or
        the reveals since the last call (belief="reveals")."""
        import jax
        jnp = self.jnp
        if self.belief == "full" and trk.boards:
            for board, _ in trk.boards:
                if game["bel"] is None:
                    game["bel"] = self._bel_init(jnp.asarray(trk.team["species"][trk.o], jnp.int32))
                else:
                    game["bel"] = self._bel_step(game["bel"], game["prev"], jax.tree_util.tree_map(jnp.asarray, board),
                                                 jnp.asarray(trk.p, jnp.int32))
                game["prev"] = jax.tree_util.tree_map(jnp.asarray, board)
            trk.boards = []
            return game["bel"]
        from vgcjax.battle import state as S
        st = trk.state()
        if game["bel"] is None:
            game["bel"] = self._bel_init(jnp.asarray(trk.team["species"][trk.o], jnp.int32))
            game["rv"] = S.unpack_revealed(jnp.asarray(np.asarray(S.pack_revealed(S.empty_revealed()))))
        rv1 = S.unpack_revealed(jnp.asarray(st.events.rev))
        game["bel"] = self._bel_reveal(game["bel"], game["rv"], rv1, trk.o)
        game["rv"] = rv1
        return game["bel"]

    def observe(self, trk, game: dict):
        """The policy input for the tracker's current decision: (obs, request-mask dict for the own side)."""
        import jax
        st = trk.state()
        mk_both, mk_side = trk.masks()
        # a Bo1 checkpoint always sees the closed-sheet encoding (its sheet rows have the known-bits column); an
        # open-sheet checkpoint sees the opponent's sets once |showteam| showed them, else species / gender only
        f = self._obs if self.bo1 else self._obs_open
        ob = f(st, trk.p, mk_both)
        if self.pri is None:
            return ob, mk_side
        from train import belief_obs as BO
        from arena.policy import belief as AB
        bel = self.update_belief(trk, game)
        sh = AB.sharpness(jax.device_get(bel))
        game["stats"].append(dict(turn=trk.turn, entropy=sh["entropy"].tolist(), pmax=sh["pmax"].tolist(),
                                  sp_std=sh["sp_std"].tolist(), overflow=bool(bel.overflow)))
        return BO.BObs(obs=ob, bel=self._bel_obs(bel)), mk_side

    def act(self, ob) -> int:
        import jax
        self.key, k = jax.random.split(self.key)
        a, _, _ = self._act(self.params, ob, k)
        return int(a)

    def describe(self) -> dict:
        from train import policy as P
        return dict(player=self.name, d_model=self.model.d_model, depth=self.model.depth, bo1=self.bo1,
                    n_params=P.count_params(self.params), greedy=self.greedy, belief=self.belief)
