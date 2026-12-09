"""Policy analysis of one transcript: every user decision as the policy saw it, in one batched pass.

  1. coach/pipeline.py build: tracker States + request masks at every decision (host numpy) and, for Bo1
     checkpoints, the public boards at every decision / wait point.
  2. Bo1 belief chain (sequential by nature: each step reads the previous belief): arena/policy/agent.py's own
     jitted init / belief_step (the trainer's update, compiled once per process), one step per board.
  3. One jitted, vmapped pass over all decisions: observe() + belief_obs() + the policy heads (value, preview
     logits, slot-A logits and slot-B logits for every slot-A action: the full joint distribution). Batches are
     padded to fixed buckets (16 / 32 / 64 / 128 / 256) so a process compiles each bucket once, whatever the game
     length.
  4. Scatter back per decision: value (win chance), top-k joint actions with labels, the user's choice rank and
     probability, value before / after, belief top sets per opponent slot; summaries (key moments: largest value
     drops between consecutive decisions; agreement with the policy's top choice).

Re-analysis after an edit: decisions before the first changed line keep their cached results (the tracker and the
belief chain are replayed from the start, cheap; the policy pass is batched over the changed suffix only).
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

from coach import dexdata as DX
from coach import pipeline as PL

BUCKETS = (16, 32, 64, 128, 256, 512)
TOPK = 5


def _bucket(n: int) -> int:
    for b in BUCKETS:
        if n <= b:
            return b
    return ((n + 255) // 256) * 256


def parse_ckpt(spec: str):
    """'run:<dir>[@u]' | 'random[:d<model>x<depth>]' -> (kind, dir, update)."""
    if spec.startswith("run:"):
        rest = spec[4:]
        d, _, u = rest.partition("@")
        return "run", d, int(u) if u else None
    if spec.startswith("random"):
        return "random", None, None
    raise ValueError(f"unknown checkpoint spec {spec!r} (run:<dir>[@update] or random)")


class Analyzer:
    def __init__(self, ckpt: str, belief: str = "full", cache_dir: str | None = None):
        import jax
        if cache_dir:
            jax.config.update("jax_compilation_cache_dir", cache_dir)
            jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
        from arena.policy.agent import PolicyAgent
        kind, d, u = parse_ckpt(ckpt)
        t0 = time.time()
        self.agent = PolicyAgent.load(d, update=u, belief=belief) if kind == "run" else PolicyAgent.random(belief=belief)
        self.ckpt = ckpt
        self.load_s = time.time() - t0
        self._fns = {}
        self.timings = []

    def describe(self) -> dict:
        return dict(self.agent.describe(), ckpt=self.ckpt)

    # ------------------------------------------------------------------ batched policy pass
    def _batched(self):
        if "f" in self._fns:
            return self._fns["f"]
        import jax
        import jax.numpy as jnp
        from train import policy as P
        from vgcjax.env import obs as O
        ag = self.agent
        model, cfg = ag.model, ag.cfg if ag.bo1 else ag.cfg_open
        bel_obs = ag._bel_obs if ag.pri is not None else None

        def one(params, st, p, mk, bel):
            ob = O.observe(st, p, cfg, mk)
            if bel_obs is not None:
                from train import belief_obs as BO
                ob = BO.BObs(obs=ob, bel=bel_obs(bel))
            h, v, lp_prev, la, qmh = model.apply(params, ob, None, method=P.Policy.heads)
            o = ob.obs if hasattr(ob, "bel") else ob
            lpp, _ = P._masked_logp(lp_prev, o.masks_preview)
            lpa, _ = P._masked_logp(la, P.slot_a_mask(o))
            lpb = jax.vmap(lambda a: P._masked_logp(model.apply(params, h, qmh, a, method=P.Policy.slot_b_logits),
                                                    o.masks_slot[1] & o.masks_pair[a])[0])(jnp.arange(PL.NA))
            return v, lpp, lpa, lpb

        f = jax.jit(jax.vmap(one, in_axes=(None, 0, None, 0, 0)))
        self._fns["f"] = f
        return f

    def policy_pass(self, pts, beliefs, p: int):
        """pts: decision Points (no waits); beliefs: per point Belief (or None). -> numpy (v, lpp, lpa, lpb)."""
        import jax
        import jax.numpy as jnp
        n = len(pts)
        if n == 0:
            return None
        B = _bucket(n)
        idx = list(range(n)) + [n - 1] * (B - n)
        stack = lambda xs: jax.tree_util.tree_map(lambda *a: np.stack(a), *xs)   # noqa: E731
        st = stack([pts[i].state for i in idx])
        mk = stack([pts[i].mk_both for i in idx])
        if self.agent.pri is not None:
            bel = stack([jax.device_get(beliefs[i]) for i in idx])
        else:
            bel = jnp.zeros((B,), jnp.int32)
        t0 = time.time()
        f = self._batched()
        v, lpp, lpa, lpb = jax.device_get(f(self.agent.params, jax.tree_util.tree_map(jnp.asarray, st),
                                            jnp.asarray(p, jnp.int32), jax.tree_util.tree_map(jnp.asarray, mk), bel))
        self.timings.append(dict(n=n, bucket=B, seconds=round(time.time() - t0, 3)))
        return np.asarray(v)[:n], np.asarray(lpp)[:n], np.asarray(lpa)[:n], np.asarray(lpb)[:n]

    # ------------------------------------------------------------------ belief chain
    def belief_chain(self, trk) -> list:
        """Belief after each pushed board (Tracker.boards), sequential (agent.py update_belief semantics)."""
        import jax
        import jax.numpy as jnp
        ag = self.agent
        if ag.pri is None:
            return []
        out = []
        if ag.belief == "full":
            bel, prev = None, None
            for board, _ in trk.boards:
                bj = jax.tree_util.tree_map(jnp.asarray, board)
                if bel is None:
                    bel = ag._bel_init(jnp.asarray(trk.team["species"][trk.o], jnp.int32))
                else:
                    bel = ag._bel_step(bel, prev, bj, jnp.asarray(trk.p, jnp.int32))
                prev = bj
                out.append(bel)
            return out
        return out

    # ------------------------------------------------------------------ main
    def analyse(self, t: dict, previous: dict | None = None) -> dict:
        import jax
        import jax.numpy as jnp
        from vgcjax.battle import state as S
        t0 = time.time()
        full = self.agent.belief == "full" and self.agent.pri is not None
        pts, trk = PL.build(t, keep_boards=full)
        t_build = time.time() - t0
        t1 = time.time()
        chain = self.belief_chain(trk) if full else []
        dec = [x for x in pts if x.phase != "wait"]
        beliefs = []
        if self.agent.pri is not None:
            if full:
                beliefs = [chain[x.board_index] if 0 <= x.board_index < len(chain) else None for x in dec]
            else:              # reveals-only belief, per decision from its folded reveals
                beliefs = []
                bel = self.agent._bel_init(jnp.asarray(trk.team["species"][trk.o], jnp.int32))
                rv0 = S.unpack_revealed(jnp.asarray(np.asarray(S.pack_revealed(S.empty_revealed()))))
                for x in dec:
                    rv1 = S.unpack_revealed(jnp.asarray(x.state.events.rev))
                    bel = self.agent._bel_reveal(bel, rv0, rv1, trk.o)
                    rv0 = rv1
                    beliefs.append(bel)
            if beliefs and beliefs[0] is None:
                b0 = self.agent._bel_init(jnp.asarray(trk.team["species"][trk.o], jnp.int32))
                beliefs = [b if b is not None else b0 for b in beliefs]
        t_belief = time.time() - t1
        # reuse: decisions whose transcript prefix and choice are unchanged keep their policy results
        sig = [self._sig(t, x) for x in dec]
        cached = {}
        if previous and previous.get("ckpt") == self.ckpt:
            for row in previous.get("decisions", []):
                if row.get("sig"):
                    cached[row["sig"]] = row
        todo = [i for i, s in enumerate(sig) if s not in cached]
        t2 = time.time()
        res = self.policy_pass([dec[i] for i in todo], [beliefs[i] for i in todo] if beliefs else None, trk.p) if todo else None
        t_policy = time.time() - t2
        rows = []
        for i, x in enumerate(dec):
            if i in todo:
                j = todo.index(i)
                row = self._row(x, *(r[j] for r in res))
                if beliefs:
                    row["belief"] = self._belief_rows(beliefs[i], trk)
                row["sig"] = sig[i]
            else:
                row = dict(cached[sig[i]])
                row.update(key=x.key, turn=x.turn, choice=x.choice, choice_str=x.choice_str, view=x.view)
            rows.append(row)
        for i, row in enumerate(rows):
            nxt = rows[i + 1]["value"] if i + 1 < len(rows) else None
            row["value_after"] = nxt
            row["delta"] = None if nxt is None else round(nxt - row["value"], 4)
        out = dict(id=t["id"], ckpt=self.ckpt, agent=self.describe(), decisions=rows, summary=self._summary(rows),
                   timings=dict(build=round(t_build, 3), belief=round(t_belief, 3), policy=round(t_policy, 3),
                                total=round(time.time() - t0, 3), n_decisions=len(dec), n_policy=len(todo),
                                n_boards=len(trk.boards)),
                   unknown_lines=trk.unknown[:20], created=time.time())
        return out

    @staticmethod
    def _sig(t, x) -> str:
        h = hashlib.sha1(json.dumps([t["lines"][:x.cut], t["team"], t["brought"], t.get("format"), t.get("opp_sheet"),
                                     t.get("side"), x.key], sort_keys=True).encode()).hexdigest()
        return h

    def _row(self, x, v, lpp, lpa, lpb) -> dict:
        val = float(v)
        row = dict(key=x.key, turn=x.turn, phase=x.phase, value=round(val, 4), win=round(min(1, max(0, (val + 1) / 2)), 4),
                   choice=x.choice, choice_str=x.choice_str, action=x.action, view=x.view)
        if x.phase == "preview":
            p = np.exp(lpp) * x.mk_side["preview"]
            order = np.argsort(-p, kind="stable")
            names = [DX.species_name(st["species"]) for st in self._team]
            lab = lambda i: " / ".join(names[j] for j in PL.PC.PREVIEW_INDEX_INV[int(i)])   # noqa: E731
            row["top"] = [dict(a=int(i), label=lab(i), p=round(float(p[i]), 4)) for i in order[:TOPK] if p[i] > 0]
            if x.action is not None:
                row["chosen"] = dict(a=x.action, label=lab(x.action), p=round(float(p[x.action]), 4),
                                     rank=int(np.sum(p > p[x.action])) + 1)
            row["n_legal"] = int(x.mk_side["preview"].sum())
            return row
        legal = PL.MK.joint_legal(x.mk_side).reshape(PL.NA, PL.NA)
        joint = np.exp(lpa[:, None] + lpb) * legal
        z = joint.sum()
        if z > 0:
            joint = joint / z
        flat = joint.reshape(-1)
        order = np.argsort(-flat, kind="stable")
        lab = x.labels["slot"]

        def jl(j):
            a, b = int(j) // PL.NA, int(j) % PL.NA
            return f"{lab[0].get(a, a)}  +  {lab[1].get(b, b)}"
        row["top"] = [dict(a=int(j) // PL.NA, b=int(j) % PL.NA, label=jl(j), p=round(float(flat[j]), 4))
                      for j in order[:TOPK] if flat[j] > 0]
        pa = joint.sum(1)
        row["slot_a"] = [dict(a=int(a), label=lab[0].get(int(a), str(a)), p=round(float(pa[a]), 4))
                         for a in np.argsort(-pa, kind="stable")[:6] if pa[a] > 0]
        pb = joint.sum(0)
        row["slot_b"] = [dict(a=int(b), label=lab[1].get(int(b), str(b)), p=round(float(pb[b]), 4))
                         for b in np.argsort(-pb, kind="stable")[:6] if pb[b] > 0]
        row["n_legal"] = int(legal.sum())
        if x.action is not None:
            row["chosen"] = dict(a=x.action // PL.NA, b=x.action % PL.NA, label=jl(x.action),
                                 p=round(float(flat[x.action]), 4), rank=int(np.sum(flat > flat[x.action])) + 1)
        return row

    def _belief_rows(self, bel, trk, k_top=3) -> list:
        import jax
        ids = trk._I.ids
        b = jax.device_get(bel)
        pri = jax.device_get(self.agent.pri)
        lw = np.asarray(b.logw, np.float64)
        out = []
        for i in range(lw.shape[0]):
            sp = int(np.asarray(b.species)[i])
            fin = np.isfinite(lw[i])
            if not fin.any():
                out.append(dict(sheet=i, species=ids.SPECIES[sp] if sp else "", top=[]))
                continue
            w = np.where(fin, np.exp(lw[i] - lw[i][fin].max()), 0)
            p = w / w.sum()
            top = []
            for k in np.argsort(-p, kind="stable")[:k_top]:
                if p[k] <= 0:
                    continue
                mv = [ids.MOVES[m] for m in np.asarray(pri.skel_moves)[sp, k] if m > 0]
                top.append(dict(p=round(float(p[k]), 4), item=ids.ITEMS[int(np.asarray(pri.skel_item)[sp, k])] if np.asarray(pri.skel_item)[sp, k] > 0 else "",
                                ability=ids.ABILITIES[int(np.asarray(pri.skel_ability)[sp, k])] if np.asarray(pri.skel_ability)[sp, k] > 0 else "",
                                nature=ids.NATURES[int(np.asarray(pri.skel_nature)[sp, k])] if 0 <= np.asarray(pri.skel_nature)[sp, k] < len(ids.NATURES) else "",
                                moves=mv))
            spm = np.asarray(b.sp, np.float64)[i]
            mean = (spm * np.arange(spm.shape[-1])).sum(-1)
            out.append(dict(sheet=i, species=ids.SPECIES[sp] if sp else "", top=top,
                            sp_mean=[round(float(m), 1) for m in mean], off_prior=bool(np.asarray(b.off_prior)[i])))
        return out

    @staticmethod
    def _summary(rows) -> dict:
        moves = [r for r in rows if r.get("chosen")]
        agree = [r for r in moves if r["chosen"]["rank"] == 1]
        drops = sorted([r for r in rows if r.get("delta") is not None], key=lambda r: r["delta"])[:5]
        return dict(n_decisions=len(rows), n_known_choice=len(moves), agreement=round(len(agree) / len(moves), 4) if moves else None,
                    mean_p_chosen=round(float(np.mean([r["chosen"]["p"] for r in moves])), 4) if moves else None,
                    key_moments=[dict(key=r["key"], turn=r["turn"], value=r["value"], delta=r["delta"],
                                      chosen=(r.get("chosen") or {}).get("label"), rank=(r.get("chosen") or {}).get("rank"),
                                      best=(r.get("top") or [{}])[0].get("label")) for r in drops if r["delta"] < -0.01],
                    win_start=rows[0]["win"] if rows else None, win_end=rows[-1]["win"] if rows else None)

    _team = []

    def run(self, t, previous=None):
        self._team = t["team"]
        return self.analyse(t, previous)
