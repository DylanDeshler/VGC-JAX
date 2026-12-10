"""Pluggable environments for the trainer. Both have the same single-battle interface (vmapped by the trainer):

    env.reset(key)                   -> (env_state, StepOut)
    env.step(env_state, actions, key) -> (env_state, StepOut, EpisodeStats)     # auto-resets; actions i32[2]

with StepOut / Obs exactly as vgcjax.env.{api,obs} (same field names, shapes and dtypes), so the policy, bots and trainer
cannot tell them apart. The stats are StepStats: vgcjax.env.autoreset.EpisodeStats plus the PublicEvents written by the
step (ev_rec / ev_n, taken before the auto-reset so a battle's last step keeps its records; replay capture,
train/ppo.py evaluate_capture).

  RealEnv  vgcjax.env.autoreset.AutoResetEnv with team sampling replaced by train.teams.sample_pair (meta / mutated /
           generated mix). Compiling its step needs ~44 GB on CPU: use it on a GPU box only (eval_shape is fine).
           Bo1 mode (priors given; needs EngineConfig(closed_sheets=True, events=True)): each player keeps a belief
           about the opponent's sheet (vgcjax/agent/belief.py), updated every decision from the public events by
           agent/tracker.pooled_update at the batch level (batch_step: every usable observation, grids pooled across
           the batch; fastcalc likelihoods, no slow fallback rows: under vmap they would all run), and
           StepOut.obs / final_obs are BObs (Obs + BeliefObs, train/belief_obs.py). The decision state the actions
           were chosen at is kept across CONT micro-steps (belief_step's state_before).
  MockEnv  a cheap stand-in with the same shapes and real ids (teams from the same MixBank) for testing the trainer on
           a laptop. Dynamics: preview picks 4 + leads exactly like the engine's 360 orders; each turn every active mon
           uses a move (damage = base power from the real dex tables x a random roll, so 'pick high-power moves at
           live foes' is learnable and the highest-base-power bot is a real baseline), switches or passes; Mega x1.3 once
           per side; fainted actives trigger a SWITCH phase for that side only (the other side gets a pass-only mask
           and has_decision False, exercising the trainer's decision masks); 4 faints lose; a 20-turn cap with the
           engine's tiebreak (end_reason KO / TURN_CAP). Public events (moves) fill obs.events. Nothing else of the real game is modelled.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from vgcjax.agent import belief as BL
from vgcjax.agent import tracker as TR
from vgcjax.battle import events as EV
from vgcjax.battle import state as S
from vgcjax.env import actions as A
from vgcjax.env.api import StepOut
from vgcjax.env.autoreset import AutoResetEnv, EnvState, EpisodeStats
from vgcjax.env.obs import NVOL, Obs, apparent_species

from train import belief_obs as BO
from train import teams as TM

I16, I32, F32 = jnp.int16, jnp.int32, jnp.float32
NA = A.NA
PREV = jnp.asarray(A.PREVIEW_ORDERS, I32)


class StepStats(NamedTuple):
    """EpisodeStats (valid where `done`) + this step's PublicEvents: ev_rec i16[NE, 8] the records written during the
    step, oldest first (vgcjax.battle.events.new_this_step: the last NE when more were written), ev_n i32 how many were
    written (> NE = ring overflow: the oldest ev_n - NE are lost). Read before the auto-reset."""
    done: jax.Array
    winner: jax.Array
    turns: jax.Array
    steps: jax.Array
    end_reason: jax.Array
    team_ids: jax.Array
    opp_policy_id: jax.Array
    preview_actions: jax.Array
    megas: jax.Array
    remaining: jax.Array
    hp_frac: jax.Array
    error_flags: jax.Array
    ev_rec: jax.Array
    ev_n: jax.Array


assert StepStats._fields[:len(EpisodeStats._fields)] == EpisodeStats._fields


def _with_events(stats: EpisodeStats, st: S.State) -> StepStats:
    rec, _ = EV.new_this_step(st)
    n = (st.events.count - st.events.step_start).astype(I32)
    return StepStats(*stats, ev_rec=jnp.where((jnp.arange(S.NE) < n)[:, None], rec, 0).astype(I16), ev_n=n)


def _tables():
    from vgcjax.core.dex import load_tables_np
    t = load_tables_np()
    return t["move_bp"].astype(np.float32), t["species_base_stats"].astype(np.float32)


def batch_step(env, es, actions, keys):
    """[B] battles in one step: env.batch_step when the env has one (RealEnv: batch-level belief pooling), else
    vmap(env.step). Use this, not jax.vmap(env.step), for batched rollouts."""
    if hasattr(env, "batch_step"):
        return env.batch_step(es, actions, keys)
    return jax.vmap(env.step)(es, actions, keys)


# --------------------------------------------------------------------------------------------------------------------
@struct.dataclass
class BEnvState:
    env: EnvState
    dec: S.State          # the last decision state (state_before of the next belief update)
    bel: BL.Belief        # stacked [2]: player p's belief about side 1 - p


class RealEnv(AutoResetEnv):
    """The engine, with the trainer's team mix. cfg: vgcjax.config.EngineConfig; dex: vgcjax.core.dex.load_dex.
    pri (vgcjax.agent.belief.Priors) switches on Bo1 beliefs (module docstring); n_taken / n_dealt / n_speed are the
    per-decision observation capacities (>= 1) and pools the shared grid pools per belief (agent/tracker.py
    pooled_update; reveals are always applied)."""

    def __init__(self, cfg, dex, mix: TM.MixBank, weights=(0.95, 0.05, 0.0), mut_ops=3, pri=None, n_taken=4,
                 n_dealt=4, n_speed=4, pools=(1.2, 0.8, 1.2)):
        super().__init__(cfg, dex, mix.bank)
        self.mix, self.weights, self.mut_ops = mix, tuple(weights), int(mut_ops)
        self.move_bp = jnp.asarray(_tables()[0])
        self.name = "real"
        self.step_events = True          # step() returns StepStats (PublicEvents of the step)
        self.pri, self.budget = pri, (int(n_taken), int(n_dealt), int(n_speed))
        self.pools = tuple(float(x) for x in pools)
        if pri is not None and not (cfg.closed_sheets and cfg.events):
            raise ValueError("Bo1 beliefs need EngineConfig(closed_sheets=True, events=True)")

    # ---- Bo1 beliefs
    def _init_beliefs(self, st):
        # the opponent's species as team preview shows them (apparent: Greninja-Bond reads Greninja); the true forme
        # would leak hidden information and has no prior skeletons of its own
        sp = apparent_species(st.team.species.astype(I32))
        return jax.vmap(lambda p: BL.init(self.pri, sp[1 - p]))(jnp.arange(2))

    def _bobs(self, obs, bel):
        return BO.BObs(obs=obs, bel=jax.vmap(lambda b: BO.belief_obs(b, self.pri))(bel))

    def step(self, es, actions, key):
        """One battle (batch_step on a batch of 1)."""
        e1 = lambda x: x[None]                                                       # noqa: E731
        es, out, stats = self.batch_step(jax.tree_util.tree_map(e1, es), actions[None], key[None])
        return jax.tree_util.tree_map(lambda x: x[0], (es, out, stats))

    def batch_step(self, es, actions, keys):
        """[B] battles: the engine step per battle, then one batch-level Bo1 belief update (agent/tracker.py
        pooled_update: every usable observation of the decision, grids pooled across the batch), then the auto-reset
        and observations per battle. keys [B]."""
        if self.pri is None:
            return jax.vmap(self._step_open)(es, actions, keys)
        ks = jax.vmap(jax.random.split)(keys)
        st, out, pa = jax.vmap(self._engine)(es, actions, ks[:, 0])
        nt, nd, ns = self.budget
        pt, pd, ps = self.pools
        bel = TR.pooled_update(es.bel, self.pri, es.dec, st, jax.vmap(EV.new_this_step)(st), self.cfg, self.dex,
                               n_taken=nt, n_dealt=nd, n_speed=ns, pool_taken=pt, pool_dealt=pd, pool_speed=ps)
        return jax.vmap(self._finish)(es, st, out, pa, bel, ks[:, 1])

    def _engine(self, es, actions, k_step):
        from vgcjax.env import api
        inner = es.env
        was_preview = inner.state.meta.phase == S.PREVIEW
        st, out = api.step(inner.state, actions, k_step, self.cfg, self.dex)
        pa = jnp.where(was_preview, jnp.asarray(actions, I32), inner.preview_actions)
        return st, out, pa

    def _finish(self, es, st, out, pa, bel, k_reset):
        from vgcjax.env import api
        inner, cfg, dex = es.env, self.cfg, self.dex
        decided = st.meta.phase != S.CONT
        dec = jax.tree_util.tree_map(lambda a, b: jnp.where(decided, a, b), st, es.dec)
        done = out.terminated | out.truncated
        sh = out.shaping
        stats = EpisodeStats(done=done, winner=st.meta.winner, turns=st.meta.turn, steps=inner.steps + 1,
                             end_reason=st.meta.ended_reason, team_ids=inner.team_ids,
                             opp_policy_id=inner.opp_policy_id, preview_actions=pa,
                             megas=st.sides.mega_used.astype(jnp.int8), remaining=st.sides.pokemon_left,
                             hp_frac=sh[:, 0], error_flags=st.meta.error_flags)
        stats = _with_events(stats, st)
        cont = BEnvState(env=EnvState(state=st, team_ids=inner.team_ids, opp_policy_id=inner.opp_policy_id,
                                      steps=inner.steps + 1, preview_actions=pa), dec=dec, bel=bel)
        f_env = self._fresh(k_reset, inner.opp_policy_id)
        fresh = BEnvState(env=f_env, dec=f_env.state, bel=self._init_beliefs(f_env.state))
        nxt = jax.tree_util.tree_map(lambda a, b: jnp.where(done, a, b), fresh, cont)
        out_new = api.make_stepout(nxt.env.state, cfg, dex)
        out_new = out_new.replace(obs=self._bobs(out_new.obs, nxt.bel), final_obs=self._bobs(out.obs, bel),
                                  reward=out.reward, terminated=out.terminated, truncated=out.truncated)
        return nxt, out_new, stats

    def _step_open(self, es, actions, key):
        """AutoResetEnv.step (open sheets, no beliefs) with the step's PublicEvents in the stats."""
        from vgcjax.env import api
        k_step, k_reset = jax.random.split(key)
        was_preview = es.state.meta.phase == S.PREVIEW
        st, out = api.step(es.state, actions, k_step, self.cfg, self.dex)
        done = out.terminated | out.truncated
        pa = jnp.where(was_preview, jnp.asarray(actions, I32), es.preview_actions)
        sh = out.shaping
        stats = EpisodeStats(done=done, winner=st.meta.winner, turns=st.meta.turn, steps=es.steps + 1,
                             end_reason=st.meta.ended_reason, team_ids=es.team_ids, opp_policy_id=es.opp_policy_id,
                             preview_actions=pa, megas=st.sides.mega_used.astype(jnp.int8),
                             remaining=st.sides.pokemon_left, hp_frac=sh[:, 0], error_flags=st.meta.error_flags)
        cont = EnvState(state=st, team_ids=es.team_ids, opp_policy_id=es.opp_policy_id, steps=es.steps + 1,
                        preview_actions=pa)
        fresh = self._fresh(k_reset, es.opp_policy_id)
        nxt = jax.tree_util.tree_map(lambda a, b: jnp.where(done, a, b), fresh, cont)
        out_new = api.make_stepout(nxt.state, self.cfg, self.dex, final_obs=out.obs)
        out_new = out_new.replace(reward=out.reward, terminated=out.terminated, truncated=out.truncated)
        return nxt, out_new, _with_events(stats, st)

    def _fresh(self, key, opp_policy_id):
        from vgcjax.env import api
        team, ids, kind = TM.sample_pair(key, self.mix, self.weights, self.mut_ops)
        st = api.init(key, team, self.cfg, self.dex)
        return EnvState(state=st, team_ids=ids + kind * self.mix.bank.species.shape[0],
                        opp_policy_id=jnp.asarray(opp_policy_id, I32), steps=jnp.zeros((), I32),
                        preview_actions=jnp.full(2, -1, I32))

    def reset(self, key):
        es, out = super().reset(key, 0)
        if self.pri is None:
            return es, out
        bel = self._init_beliefs(es.state)
        ob = self._bobs(out.obs, bel)
        return BEnvState(env=es, dec=es.state, bel=bel), out.replace(obs=ob, final_obs=ob)


# --------------------------------------------------------------------------------------------------------------------
def _rec(t, kind, actor=-1, target=-1, move=0, v1=0, v2=0, flags=0):
    return jnp.stack([jnp.asarray(x, I32) for x in (t, kind, actor, target, move, v1, v2, flags)])


def _pct(hp, maxhp):
    return jnp.where(hp > 0, jnp.maximum(jnp.floor(100 * hp / jnp.maximum(maxhp, 1.0)), 1), 0).astype(I32)


def _compact(recs, ok):
    """Valid records first (order kept), zero-padded to [NE, 8]; (records, count)."""
    r = jnp.stack(recs)
    v = jnp.stack([jnp.asarray(x, bool) for x in ok])
    order = jnp.argsort(~v, stable=True)
    r = jnp.where(v[order][:, None], r[order], 0)
    pad = jnp.zeros((max(S.NE - r.shape[0], 0), 8), I32)
    return jnp.concatenate([r, pad])[:S.NE], jnp.sum(v.astype(I32))


@struct.dataclass
class MockState:
    team: S.Team
    team_ids: jax.Array    # i32[2]
    phase: jax.Array       # i32
    turn: jax.Array        # i32
    brought: jax.Array     # i32[2,4] sheet idx of brought order b
    hp: jax.Array          # f32[2,4]
    maxhp: jax.Array       # f32[2,4]
    active: jax.Array      # i32[2,2] brought idx or -1
    seen: jax.Array        # bool[2,4]
    mega_used: jax.Array   # bool[2]
    mega_on: jax.Array     # bool[2,4]
    last_move: jax.Array   # i32[2,4]
    events: jax.Array      # i32[16,8] absolute refs (side*4 + b), converted per observer
    step_ev: jax.Array     # i32[NE,8] records written by the last step (replay capture: SWITCH / MOVE / DAMAGE /
                           # FAINT / TURN, oldest first, zero-padded)
    step_n: jax.Array      # i32 number of valid step_ev rows
    steps: jax.Array
    preview_actions: jax.Array


class MockEnv:
    def __init__(self, mix: TM.MixBank, weights=(0.95, 0.05, 0.0), mut_ops=3, max_turns=20, pri=None):
        """pri: Bo1 mode like RealEnv: closed-sheet rows (+ known-bits column) and BObs with the static prior belief
        (the mock has no real events to update it with: it exercises shapes and the policy's belief path)."""
        self.mix, self.weights, self.mut_ops, self.max_turns = mix, tuple(weights), int(mut_ops), max_turns
        self.pri = pri
        bp, base = _tables()
        self.move_bp = jnp.asarray(bp)
        self.base = jnp.asarray(base)
        self.name = "mock"
        self.step_events = True

    # ---- state ----
    def _fresh(self, key):
        team, ids, kind = TM.sample_pair(key, self.mix, self.weights, self.mut_ops)
        z = jnp.zeros((2, 4), I32)
        return MockState(team=team, team_ids=ids + kind * self.mix.bank.species.shape[0],
                         phase=jnp.asarray(S.PREVIEW, I32), turn=jnp.zeros((), I32), brought=z,
                         hp=jnp.zeros((2, 4), F32), maxhp=jnp.ones((2, 4), F32), active=jnp.full((2, 2), -1, I32),
                         seen=jnp.zeros((2, 4), bool), mega_used=jnp.zeros(2, bool), mega_on=jnp.zeros((2, 4), bool),
                         last_move=z, events=jnp.zeros((16, 8), I32), step_ev=jnp.zeros((S.NE, 8), I32),
                         step_n=jnp.zeros((), I32), steps=jnp.zeros((), I32),
                         preview_actions=jnp.full(2, -1, I32))

    def _can_mega(self, ms, s):
        return (ms.team.item[s, ms.brought[s]].astype(I32) % 7 == 0) & (ms.team.item[s, ms.brought[s]] > 0)

    def _alive(self, ms):
        return ms.hp > 0

    def masks(self, ms):
        alive = self._alive(ms)
        slot, pair, prev = [], [], []
        is_sw = (jnp.arange(NA) >= 24) & (jnp.arange(NA) < 28)
        is_mega = (jnp.arange(NA) < 24) & (jnp.arange(NA) % 2 == 1)
        sw_b = jnp.clip(jnp.arange(NA) - 24, 0, 3)
        pass_only = jnp.zeros(NA, bool).at[28].set(True)
        for s in range(2):
            act = ms.active[s]
            bench = alive[s] & (jnp.arange(4) != act[0]) & (jnp.arange(4) != act[1])
            rows = []
            needs = [(act[k] < 0) | ~alive[s, jnp.maximum(act[k], 0)] for k in range(2)]
            # PS forces a switch when able: pass only if there are fewer bench mons than slots to fill
            can_pass = jnp.sum(bench.astype(I32)) < needs[0].astype(I32) + needs[1].astype(I32)
            for k in range(2):
                b = jnp.maximum(act[k], 0)
                present = (act[k] >= 0) & alive[s, b]
                mv = ms.team.moves[s, ms.brought[s, b]]
                foe = ms.active[1 - s]
                foe_ok = jnp.stack([(foe[j] >= 0) & alive[1 - s, jnp.maximum(foe[j], 0)] for j in range(2)])
                ally = (act[1 - k] >= 0) & alive[s, jnp.maximum(act[1 - k], 0)]
                tgt = jnp.stack([foe_ok[0], foe_ok[1], ally])
                cm = self._can_mega(ms, s)[b] & ~ms.mega_used[s] & ~ms.mega_on[s, b]
                a = jnp.arange(24)
                mvo = (mv[a // 6] > 0) & tgt[(a % 6) // 2] & ((a % 2 == 0) | cm)
                move_mask = jnp.concatenate([mvo, bench, jnp.zeros(1, bool)])
                move_mask = jnp.where(jnp.any(move_mask), move_mask, pass_only)
                need = (act[k] < 0) | ~alive[s, b]
                sw_mask = jnp.where(need & jnp.any(bench), jnp.concatenate([jnp.zeros(24, bool), bench, can_pass[None]]),
                                    pass_only)
                rows.append(jnp.where(ms.phase == S.MOVE, jnp.where(present, move_mask, pass_only),
                                      jnp.where(ms.phase == S.SWITCH, sw_mask, jnp.ones(NA, bool))))
            slot.append(jnp.stack(rows))
            pr = ~(is_mega[:, None] & is_mega[None, :]) & ~(is_sw[:, None] & is_sw[None, :] & (sw_b[:, None] == sw_b[None, :]))
            # SWITCH phase: not both slots passing while a needed switch is possible (PS fills as many as it can)
            stall = (ms.phase == S.SWITCH) & jnp.any(bench) & (needs[0] | needs[1])
            pr = pr & ~(stall & (jnp.arange(NA)[:, None] == 28) & (jnp.arange(NA)[None, :] == 28))
            pair.append(jnp.where(ms.phase == S.DONE, True, pr))
            prev.append(jnp.where(ms.phase == S.PREVIEW, jnp.asarray(A.CANONICAL), True))
        return {"slot": jnp.stack(slot), "pair_ok": jnp.stack(pair), "preview": jnp.stack(prev)}

    def has_decision(self, ms, mk):
        out = []
        for s in range(2):
            nj = jnp.sum(A.joint_mask(mk, s).astype(I32))
            npv = jnp.sum(mk["preview"][s].astype(I32))
            out.append(jnp.where(ms.phase == S.PREVIEW, npv > 1, nj > 1))
        return jnp.stack(out) & (ms.phase != S.DONE)

    def shaping(self, ms):
        alive = self._alive(ms) & (ms.phase != S.PREVIEW)
        hpf = jnp.sum(jnp.where(alive, ms.hp / ms.maxhp, 0.0), axis=1)
        left = jnp.where(ms.phase == S.PREVIEW, 4.0, jnp.sum(alive, axis=1).astype(F32))
        return jnp.stack([hpf, left, 4.0 - left, ms.mega_used.astype(F32)], axis=1)

    def observe(self, ms, p, mk):
        o = 1 - p
        alive = self._alive(ms)
        started = ms.phase != S.PREVIEW
        sh = self.shaping(ms)
        must = jnp.stack([jnp.sum(mk["slot"][p, k].astype(I32)) > 1 for k in range(2)])
        meta = jnp.stack([ms.phase, ms.turn, jnp.maximum(self.max_turns - ms.turn, 0),
                          (jnp.any(self._can_mega(ms, p)) & ~ms.mega_used[p]).astype(I32), must[0].astype(I32),
                          must[1].astype(I32), jnp.zeros((), I32), ms.mega_used[o].astype(I32)]).astype(I16)
        field = jnp.zeros(4 + 2 * S.NPW, I16)
        side = jnp.zeros((2, 3 + S.NSC), I32)
        for k, s in enumerate((p, o)):
            side = side.at[k, 0].set(sh[s, 1].astype(I32)).at[k, 1].set(sh[s, 2].astype(I32))
            side = side.at[k, 2].set(ms.mega_used[s].astype(I32))
        t = ms.team
        sheet_rows = []
        for k, s in enumerate((p, o)):
            inb = jnp.any(ms.brought[s][None, :] == jnp.arange(6)[:, None], axis=1) & started   # [6]
            bidx = jnp.argmax(ms.brought[s][None, :] == jnp.arange(6)[:, None], axis=1)
            rev = inb & ms.seen[s, bidx]
            code = jnp.where(k == 0, jnp.where(started, jnp.where(inb, 1, 2), 0), jnp.where(rev, 1, 0))
            sheet_rows.append(jnp.concatenate([jnp.stack([t.species[s], t.item[s], t.ability[s], t.nature[s], t.gender[s]],
                                                         1).astype(I32), t.moves[s].astype(I32),
                                               jnp.stack([code, rev.astype(I32)], 1)], 1))
        sheet = jnp.stack(sheet_rows).astype(I16)
        if self.pri is not None:          # closed sheets: opponent rows keep species + gender; known-bits column
            keep = jnp.zeros(11, bool).at[0].set(True).at[4].set(True).at[9].set(True).at[10].set(True)
            sheet = sheet.at[1].set(jnp.where(keep[None, :], sheet[1], 0))
            sheet = sheet.at[1, :, 0].set(apparent_species(sheet[1, :, 0]).astype(I16))   # '|poke|' species
            known = jnp.stack([jnp.full(6, 63), jnp.zeros(6)]).astype(I16)[..., None]
            sheet = jnp.concatenate([sheet, known], -1)
        base = self.base[t.species[p].astype(I32)]                                          # [6,6]
        inb = jnp.any(ms.brought[p][None, :] == jnp.arange(6)[:, None], axis=1) & started
        bidx = jnp.argmax(ms.brought[p][None, :] == jnp.arange(6)[:, None], axis=1)
        own = jnp.concatenate([base[:, 1:] * 2, t.sp[p].astype(F32), ms.hp[p, bidx][:, None], ms.maxhp[p, bidx][:, None],
                               jnp.full((6, 4), 10.0), bidx[:, None].astype(F32)], 1)
        own = jnp.where(inb[:, None], own, 0).astype(I16)
        mon_rows = []
        for k, s in enumerate((p, o)):
            rows = []
            for b in range(4):
                sh_i = ms.brought[s, b]
                pos = jnp.where(ms.active[s, 0] == b, 0, jnp.where(ms.active[s, 1] == b, 1, -1))
                hp = jnp.where(k == 0, ms.hp[s, b], jnp.ceil(100 * ms.hp[s, b] / ms.maxhp[s, b]))
                mx = jnp.where(k == 0, ms.maxhp[s, b], 100.0)
                row = jnp.concatenate([jnp.stack([jnp.ones((), F32), sh_i.astype(F32), pos.astype(F32), hp,
                                                  jnp.zeros(()), mx, jnp.zeros(()), (~alive[s, b]).astype(F32),
                                                  (t.species[s, sh_i] if k == 0 else
                                                   apparent_species(t.species[s, sh_i])).astype(F32),
                                                  t.item[s, sh_i].astype(F32),
                                                  t.ability[s, sh_i].astype(F32), ms.last_move[s, b].astype(F32),
                                                  jnp.zeros(())]),
                                       jnp.zeros(7), jnp.stack([self._can_mega(ms, s)[b].astype(F32),
                                                                (pos >= 0).astype(F32)])])
                vis = started & ((k == 0) | ms.seen[s, b])
                rows.append(jnp.where(vis, row, 0.0))
            rows = jnp.stack(rows)
            if k == 1:
                key = jnp.where(ms.seen[s], ms.brought[s], 99)
                rows = rows[jnp.argsort(key, stable=True)]
            mon_rows.append(rows)
        mon = jnp.stack(mon_rows).astype(I16)
        ev = ms.events

        def conv(r):
            side_ = jnp.clip(r // 4, 0, 1)
            return jnp.where(r >= 0, (side_ ^ p) * 6 + ms.brought[side_, jnp.clip(r % 4, 0, 3)], -1)
        ev = ev.at[:, 2].set(conv(ev[:, 2])).at[:, 3].set(conv(ev[:, 3]))
        ev = jnp.where(ev[:, 1:2] == EV.EV_NONE, 0, ev).astype(I16)
        ob = Obs(meta=meta, field=field, side=side.astype(I16), sheet=sheet, own=own, mon=mon, events=ev,
                 masks_slot=mk["slot"][p], masks_pair=mk["pair_ok"][p], masks_preview=mk["preview"][p],
                 vol=jnp.zeros((2, 4, NVOL), I16))
        if self.pri is None:
            return ob
        return BO.BObs(obs=ob, bel=BO.prior_obs(self.pri, apparent_species(t.species[o].astype(I32))))

    def outcome(self, ms):
        sh = self.shaping(ms)
        done = ms.phase == S.DONE
        left, hpf = sh[:, 1], sh[:, 0]
        w = jnp.where(left[0] != left[1], jnp.where(left[0] > left[1], 0, 1),
                      jnp.where(hpf[0] != hpf[1], jnp.where(hpf[0] > hpf[1], 0, 1), 2))
        r = jnp.stack([(w == 0).astype(F32) - (w == 1), (w == 1).astype(F32) - (w == 0)])
        return jnp.where(done, r, 0.0), w

    def make_stepout(self, ms, final_obs=None):
        mk = self.masks(ms)
        obs = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), self.observe(ms, 0, mk), self.observe(ms, 1, mk))
        r, _ = self.outcome(ms)
        done = ms.phase == S.DONE
        return StepOut(obs=obs, final_obs=obs if final_obs is None else final_obs, reward=r, terminated=done,
                       truncated=jnp.zeros((), bool), has_decision=self.has_decision(ms, mk),
                       phase=ms.phase.astype(jnp.int8), error_flags=jnp.zeros((), jnp.uint32), shaping=self.shaping(ms))

    def reset(self, key):
        ms = self._fresh(key)
        return ms, self.make_stepout(ms)

    # ---- dynamics ----
    def _apply(self, ms, actions, key):
        actions = jnp.asarray(actions, I32)
        # preview
        order = PREV[jnp.clip(actions, 0, 359)]                                            # [2,4]
        base_hp = self.base[jnp.take_along_axis(ms.team.species.astype(I32), order, 1), 0]
        maxhp = 2 * base_hp + 60.0
        lead_ev = [_rec(0, EV.EV_SWITCH, s * 4 + b, v1=100) for s in range(2) for b in range(2)] + \
            [_rec(0, EV.EV_TURN, v1=1)]
        pv_ev, pv_n = _compact(lead_ev, [True] * 5)
        pv = ms.replace(phase=jnp.asarray(S.MOVE, I32), brought=order, hp=maxhp, maxhp=maxhp,
                        active=jnp.tile(jnp.array([[0, 1]], I32), (2, 1)), seen=jnp.zeros((2, 4), bool).at[:, :2].set(True),
                        preview_actions=actions, step_ev=pv_ev, step_n=pv_n)
        # battle turn (MOVE or SWITCH): decode, validate, switches first, then simultaneous damage
        mk = self.masks(ms)
        sl = jnp.stack([actions // NA, actions % NA], 1)                                    # [2,2]
        ok = jnp.stack([A.joint_mask(mk, s)[jnp.clip(actions[s], 0, NA * NA - 1)] for s in range(2)])
        first = jnp.stack([jnp.argmax(A.joint_mask(mk, s)) for s in range(2)])
        sl = jnp.where(ok[:, None], sl, jnp.stack([first // NA, first % NA], 1))
        active = ms.active
        is_sw = (sl >= 24) & (sl < 28)
        active = jnp.where(is_sw, sl - 24, active)
        seen = ms.seen | jnp.any(jnp.arange(4)[None, None, :] == active[:, :, None], axis=1)
        hp = ms.hp
        mega_on, mega_used = ms.mega_on, ms.mega_used
        last_move = ms.last_move
        new_ev = []
        rec_sw, ok_sw, rec_mv, ok_mv = [], [], [], []
        dmg = jnp.zeros((2, 4), F32)
        rolls = jax.random.uniform(key, (2, 2), minval=0.85, maxval=1.0)
        for s in range(2):
            for k in range(2):
                a = sl[s, k]
                b = jnp.maximum(active[s, k], 0)
                is_mv = (a < 24) & (ms.phase == S.MOVE) & (active[s, k] >= 0)
                m = jnp.clip(a // 6, 0, 3)
                t = (a % 6) // 2
                mega = is_mv & (a % 2 == 1)
                mega_on = mega_on.at[s, b].set(mega_on[s, b] | mega)
                mega_used = mega_used.at[s].set(mega_used[s] | mega)
                mid = ms.team.moves[s, ms.brought[s, b], m].astype(I32)
                tgt_side = jnp.where(t == 2, s, 1 - s)
                tgt_b = jnp.where(t == 2, active[s, 1 - k], active[1 - s, jnp.clip(t, 0, 1)])
                frac = self.move_bp[mid] / 220.0 * rolls[s, k] * jnp.where(mega_on[s, b], 1.3, 1.0)
                hit = is_mv & (tgt_b >= 0)
                tb = jnp.maximum(tgt_b, 0)
                dmg = dmg.at[tgt_side, tb].add(jnp.where(hit, frac * ms.maxhp[tgt_side, tb], 0.0))
                last_move = last_move.at[s, b].set(jnp.where(is_mv, mid, last_move[s, b]))
                new_ev.append(jnp.where(is_mv, jnp.stack([ms.turn + 1, jnp.asarray(EV.EV_MOVE, I32), s * 4 + b,
                                                          jnp.where(hit, tgt_side * 4 + tb, -1), mid,
                                                          jnp.zeros((), I32), jnp.zeros((), I32), mega.astype(I32)]),
                                        jnp.zeros(8, I32)))
                rec_mv.append(_rec(ms.turn, EV.EV_MOVE, s * 4 + b, jnp.where(hit, tgt_side * 4 + tb, -1), mid))
                ok_mv.append(is_mv)
                sw = is_sw[s, k] & ((ms.phase == S.MOVE) | (ms.phase == S.SWITCH))
                rec_sw.append(_rec(ms.turn, EV.EV_SWITCH, s * 4 + active[s, k],
                                   v1=_pct(ms.hp[s, active[s, k]], ms.maxhp[s, active[s, k]])))
                ok_sw.append(sw)
        hp = jnp.maximum(hp - dmg, 0.0)
        alive = hp > 0
        step_ev = jnp.stack(new_ev)
        events = jnp.concatenate([ms.events, step_ev])[-16:]
        turn = ms.turn + (ms.phase == S.MOVE).astype(I32)
        # replay records (StepStats.ev_rec): switches, moves, damage, faints, the next turn
        hit_any = (dmg > 0) & (ms.phase == S.MOVE)
        rec_dmg = [_rec(ms.turn, EV.EV_DAMAGE, s * 4 + b, v1=_pct(hp[s, b], ms.maxhp[s, b])) for s in range(2)
                   for b in range(4)]
        ok_dmg = [hit_any[s, b] for s in range(2) for b in range(4)]
        fainted = (ms.hp > 0) & ~alive & (ms.phase == S.MOVE)
        rec_ft = [_rec(ms.turn, EV.EV_FAINT, s * 4 + b) for s in range(2) for b in range(4)]
        ok_ft = [fainted[s, b] for s in range(2) for b in range(4)]
        ends = jnp.any(~jnp.any(alive, axis=1)) | (turn >= self.max_turns)
        step_rec, step_n = _compact(rec_sw + rec_mv + rec_dmg + rec_ft + [_rec(turn, EV.EV_TURN, v1=turn)],
                                    ok_sw + ok_mv + ok_dmg + ok_ft + [(ms.phase == S.MOVE) & ~ends])
        lost = ~jnp.any(alive, axis=1)
        need = jnp.zeros((), bool)
        for s in range(2):
            bench = alive[s] & (jnp.arange(4) != active[s, 0]) & (jnp.arange(4) != active[s, 1])
            for k in range(2):
                emp = (active[s, k] < 0) | ~alive[s, jnp.maximum(active[s, k], 0)]
                need = need | (emp & jnp.any(bench))
        phase = jnp.where(jnp.any(lost) | (turn >= self.max_turns), S.DONE, jnp.where(need, S.SWITCH, S.MOVE))
        bt = ms.replace(phase=phase.astype(I32), turn=turn, hp=hp, active=active, seen=seen, mega_on=mega_on,
                        mega_used=mega_used, last_move=last_move, events=events, step_ev=step_rec, step_n=step_n)
        out = jax.tree_util.tree_map(lambda x, y: jnp.where(ms.phase == S.PREVIEW, x, y), pv, bt)
        out = jax.tree_util.tree_map(lambda x, y: jnp.where(ms.phase == S.DONE, x, y), ms, out)
        return out.replace(steps=ms.steps + 1)

    def step(self, ms, actions, key):
        k_step, k_reset = jax.random.split(key)
        st = self._apply(ms, actions, k_step)
        out = self.make_stepout(st)
        done = out.terminated | out.truncated
        _, w = self.outcome(st)
        sh = out.shaping
        ko = jnp.any(~jnp.any(self._alive(st), axis=1))
        reason = jnp.where(done, jnp.where(ko, S.END_KO, S.END_TURN_CAP), S.END_NONE).astype(I32)
        stats = EpisodeStats(done=done, winner=w.astype(jnp.int8), turns=st.turn, steps=st.steps, end_reason=reason,
                             team_ids=st.team_ids, opp_policy_id=jnp.zeros((), I32), preview_actions=st.preview_actions,
                             megas=st.mega_used.astype(jnp.int8), remaining=sh[:, 1].astype(jnp.int8),
                             hp_frac=sh[:, 0], error_flags=jnp.zeros((), jnp.uint32))
        stats = StepStats(*stats, ev_rec=st.step_ev.astype(I16), ev_n=st.step_n)
        fresh = self._fresh(k_reset)
        nxt = jax.tree_util.tree_map(lambda a, b: jnp.where(done, a, b), fresh, st)
        out_new = self.make_stepout(nxt, final_obs=out.obs)
        out_new = out_new.replace(reward=out.reward, terminated=out.terminated, truncated=out.truncated)
        return nxt, out_new, stats
