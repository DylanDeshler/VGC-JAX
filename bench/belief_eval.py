"""Bo1 belief quality against the hidden truth: heuristic-vs-heuristic battles on the trainer's RealEnv (same team mix,
priors, fastcalc and static update budgets as train/pilot_ppo.py), scoring each player's belief about the opponent's
sheet at every decision state against the real sheet (State.team), next to the prior alone.

    uv run python bench/belief_eval.py --n_envs 512 --steps 240 --budget 1,1,1 --out reports/belief_eval_b111.npz

Per (env, player, opponent sheet slot) and decision step it records:
  p_item / p_ability / p_nature   posterior probability of the true value (marginal over the 16 prior skeletons)
  p_moves                         mean over the 4 true moves of P(move in the set)
  map_item / map_ability / map_moves   the MAP skeleton is right (moves: fraction of the 4 true moves it has)
  sp_mae                          mean |E[SP] - true SP| over the 6 stats (SP 0..32)
  ...0 versions                   the same for the prior alone (belief.init on the same species)
  sup_item / sup_ability / sup_set   the true value / whole set is in the prior's skeleton list (coverage ceiling)
  known                           Revealed bits for the slot (bit 0 item, 1 ability, 2.. moves)
plus turn, phase, overflow, off_prior and the team source, and per decision the observation counts the tracker's
scan finds (cnt: taken, dealt, speed pairs, raw pushes) and the event count (ev_n > NE: records lost to the ring). GPU box only (compiles RealEnv.step: ~20 min, ~23 GB host).
"""
from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from train import bots, envs as E, teams as TM
from vgcjax.agent import belief as BL
from vgcjax.agent import tracker as TR
from vgcjax.battle import common as C
from vgcjax.battle import revealed as RV
from vgcjax.battle import state as S
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex

F32, I32 = jnp.float32, jnp.int32
tmap = jax.tree_util.tree_map


def score(b: BL.Belief, pri: BL.Priors, team: S.Team, o, known):
    """One player's belief about side o vs side o's true sheet -> dict of [6] arrays."""
    sp = b.species
    it, ab, na = pri.skel_item[sp], pri.skel_ability[sp], pri.skel_nature[sp]      # [6,K]
    mv = pri.skel_moves[sp]                                                         # [6,K,4]
    K = it.shape[1]
    valid = jnp.arange(K)[None, :] < pri.skel_n[sp][:, None]
    t_it, t_ab, t_na = team.item[o].astype(I32), team.ability[o].astype(I32), team.nature[o].astype(I32)
    t_mv, t_sp = team.moves[o].astype(I32), team.sp[o].astype(I32)                  # [6,4], [6,6]
    m_it, m_ab, m_na = it == t_it[:, None], ab == t_ab[:, None], na == t_na[:, None]
    has = (mv[:, :, :, None] == t_mv[:, None, None, :]).any(2) & (t_mv[:, None, :] > 0)   # [6,K,4] true move j in k
    n_true = jnp.maximum((t_mv > 0).sum(-1), 1)
    full = m_it & m_ab & m_na & (has.sum(-1) == n_true[:, None]) & valid

    def marg(pk):
        k_map = jnp.argmax(pk, -1)
        take = lambda x: jnp.take_along_axis(x, k_map[:, None], 1)[:, 0]
        return dict(p_item=(pk * m_it).sum(-1), p_ability=(pk * m_ab).sum(-1), p_nature=(pk * m_na).sum(-1),
                    p_moves=(pk[:, :, None] * has).sum((1, 2)) / n_true,
                    map_item=take(m_it), map_ability=take(m_ab), map_nature=take(m_na),
                    map_moves=take(has.sum(-1)) / n_true, p_set=(pk * full).sum(-1), pmax=pk.max(-1))

    pk = jax.nn.softmax(jnp.where(valid, b.logw, -jnp.inf), -1)
    w0 = jnp.where(valid, pri.skel_w[sp], 0.0)
    pk0 = w0 / jnp.maximum(w0.sum(-1, keepdims=True), 1e-12)
    v = jnp.arange(BL.NSP, dtype=F32)
    mae = lambda m: jnp.abs((m * v).sum(-1) - t_sp).mean(-1)
    out = marg(pk)
    out.update({k + "0": x for k, x in marg(pk0).items()})
    out.update(sp_mae=mae(b.sp), sp_mae0=mae(pri.sp_marg[sp]), sup_item=(m_it & valid).any(-1),
               sup_ability=(m_ab & valid).any(-1), sup_set=full.any(-1), off_prior=b.off_prior,
               known=known[o])
    return {k: x.astype(F32) for k, x in out.items()}


def obs_counts(st0, recs, valid, p, dex):
    """How many damage-taken / damage-dealt / speed-order observations belief_step's scan finds in one decision for
    player p (capacity 8 / 8 / all pairs: what a budget would need), mirroring tracker.belief_step's speed pairs."""
    o = 1 - p
    c = TR.scan_events(st0, recs, valid, p, dex, n_taken=8, n_dealt=8, n_movers=4)
    mvr = c["mvr"]
    nm = mvr.shape[0]
    side = jnp.clip(mvr[:, 1], 0, 7) // 4
    el = (mvr[:, 0] == 1) & (mvr[:, 4] == 1)
    pv = jnp.stack([el[i] & el[j] & (side[i] == o) & (side[j] == p) & (mvr[i, 3] == mvr[j, 3])
                    for i in range(nm) for j in range(nm) if i != j])
    pv = pv & ~c["speed_bad"] & ~C.trick_room(st0)
    return jnp.stack([c["tk"][:, 0].sum(), c["dl"][:, 0].sum(), pv.sum(), c["ntk"], c["ndl"], c["nmv"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_envs", type=int, default=512)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--budget", default="1,1,1", help="n_taken,n_dealt,n_speed (train/pilot_ppo.py defaults 1,1,1)")
    ap.add_argument("--stage", default="impl")
    ap.add_argument("--meta", default="data/teams/real_sheets_md_v1.jsonl")
    ap.add_argument("--priors", default="data/priors/set_priors_bo1.npz")
    ap.add_argument("--max_turns", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/belief_eval.npz")
    a = ap.parse_args()
    nt, nd, ns = (int(x) for x in a.budget.split(","))
    mix = TM.build_mix(a.stage, a.meta, "", verbose=False)
    pri = BL.load_priors(a.priors)
    cfg = EngineConfig(stage=a.stage, max_turns=a.max_turns, events=True, closed_sheets=True)
    env = E.RealEnv(cfg, load_dex(a.stage), mix, pri=pri, n_taken=nt, n_dealt=nd, n_speed=ns)
    B = a.n_envs

    def act(k, obs):
        ks = jax.random.split(k, B * 2).reshape(B, 2, -1)
        return jax.vmap(jax.vmap(lambda kk, o: bots.heuristic_bot(kk, o, env.move_bp)))(ks, obs)

    def measure(es):
        st = es.env.state
        known = jax.vmap(lambda s: RV.known_bits(RV.revealed(s)))(st)                       # [B,2,6]
        per = jax.vmap(lambda bel, team, kn: jax.vmap(lambda p: score(tmap(lambda x: x[p], bel), pri, team, 1 - p,
                                                                          kn))(jnp.arange(2)))(es.bel, st.team, known)
        per["overflow"] = jnp.broadcast_to(es.bel.overflow[:, :, None], (B, 2, 6)).astype(F32)
        return per, st.meta.turn, st.meta.phase, es.env.team_ids

    @jax.jit
    def step(es, out, k):
        k1, k2 = jax.random.split(k)
        dec0 = es.dec
        es, out, stats = E.batch_step(env, es, act(k1, out.obs), jax.random.split(k2, B))
        valid = jnp.arange(S.NE)[None, :] < stats.ev_n[:, None]
        cnt = jax.vmap(lambda s0, r, v: jax.vmap(lambda p: obs_counts(s0, r, v, p, env.dex))(jnp.arange(2)))(
            dec0, stats.ev_rec, valid)                                                  # [B,2,6]
        upd = stats.done | (es.env.state.meta.phase != S.CONT)                          # belief_step applied
        per, turn, phase, tid = measure(es)
        return es, out, stats.done, (per, turn, phase, tid, cnt, upd, stats.ev_n)

    t0 = time.time()
    es, out = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(a.seed), B))
    keys = jax.random.split(jax.random.PRNGKey(a.seed + 1), a.steps)
    rec = {}
    for i in range(a.steps):
        es, out, done, (per, turn, phase, tid, cnt, upd, ev_n) = step(es, out, keys[i])
        if i == 0:
            jax.block_until_ready(done)
            print(f"compile + first step {time.time() - t0:.0f}s", flush=True)
        h = jax.device_get(dict(per, turn=turn, phase=phase, done=done, team_ids=tid, cnt=cnt, upd=upd,
                                     ev_n=ev_n))
        for k, x in h.items():
            rec.setdefault(k, []).append(np.asarray(x, np.float16 if k in per else np.int32))
        if i % 40 == 39:
            print(f"step {i + 1}: {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(a.out, **{k: np.stack(v) for k, v in rec.items()}, budget=np.array([nt, nd, ns]),
                        n_bank=mix.bank.species.shape[0])
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
