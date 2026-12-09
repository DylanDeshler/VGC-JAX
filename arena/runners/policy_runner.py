"""Policy-checkpoint runner (runs in arena-venvs/policy: the project's deps + pikapro): our trained policy on the local
server through pikapro.showdown.ShowdownClient (MIT) with arena/policy's handler.

Contract: see common.py, with ``--policy`` a checkpoint spec instead of a built-in name:
    run:<run_dir>[@<update>]      params_<update>.msgpack (latest params_*.msgpack, else ckpt.msgpack) + config.json
    random:<d_model>x<depth>[:s<seed>][:open]   a randomly initialised policy (Bo1 unless ':open')
    <spec>+reveals                the Bo1 belief from reveals only (default: belief_step with the likelihoods)
``--greedy`` takes the argmax action (default: sample, as the trainer's evaluation does).

Each decision: the room's lines go into arena/policy/tracker.py (one player's view of the battle), the request into
arena/policy/masks.py, observe() builds the Obs, the policy picks a joint action and
vgcjax/interop/ps_choice.py to_ps_choice turns it into the choice. Before sending, the masks' legal joint actions (as
choice strings) are compared with oracle/lib/player.js legalOptions read from the same request; on a mismatch, or
when the sampled action's string is not legal, or after a rejected choice, a uniformly random legal choice is sent
instead and counted (``fallbacks``; ``mask_mismatch`` counts the parity failures). Game events add ``decisions``,
``mask_mismatch``, ``fallbacks`` (ours + pikapro's ``default`` after repeated invalid choices), ``unknown_lines``
(protocol lines the tracker could not read) and ``player`` (the rating identity, ckpt:<run>/<update>).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import common  # noqa: E402

from pikapro.showdown import BattleHandler, ShowdownClient  # noqa: E402

log = logging.getLogger("arena.policy")


def load_agent(spec: str, greedy: bool, seed: int):
    from arena.policy.agent import PolicyAgent
    if spec.endswith("+reveals"):                    # the earlier reveals-only Bo1 belief (comparison runs)
        agent = load_agent(spec[: -len("+reveals")], greedy, seed)
        return PolicyAgent(agent.model, agent.params, agent.config, agent.name + "+reveals", greedy=greedy, seed=seed,
                           belief="reveals")
    if spec.startswith("random:"):
        parts = spec.split(":")[1:]
        d, depth = (int(x) for x in parts[0].split("x"))
        s = next((int(p[1:]) for p in parts[1:] if p.startswith("s")), 0)
        bo1 = "open" not in parts[1:]
        heads = 4 if d <= 128 else 8
        return PolicyAgent.random(d_model=d, depth=depth, n_heads=heads, bo1=bo1, seed=s, greedy=greedy,
                                  name=f"ckpt:random-d{d}x{depth}-s{s}{'' if bo1 else '-open'}")
    if spec.startswith("run:"):
        rest = spec[4:]
        run, _, upd = rest.partition("@")
        return PolicyAgent.load(run, update=int(upd) if upd else None, greedy=greedy, seed=seed)
    raise SystemExit(f"bad --policy {spec!r}: run:<dir>[@u] or random:<d>x<depth>[:s<seed>]")


class Game:
    def __init__(self):
        self.tracker = None
        self.pending: list[str] = []
        self.agent_state = None
        self.decisions = 0
        self.mask_mismatch = 0
        self.fallbacks = 0
        self.rejected = False
        self.mismatch_samples: list[dict] = []
        self.think_s = 0.0


class PolicyHandler(BattleHandler):
    max_batch = 1

    def __init__(self, agent, team_of_room, seed=0):
        self.agent = agent
        self.team_of_room = team_of_room
        self.rng = random.Random(seed)

    def open(self, room):
        room.state = Game()

    def _ensure_tracker(self, room, g: Game):
        if g.tracker is None and room.side in ("p1", "p2"):
            from arena.policy.tracker import Tracker
            g.tracker = Tracker(room.side, self.team_of_room(room), closed_sheets=self.agent.bo1)
            g.agent_state = self.agent.new_battle()
            self.agent.attach(g.tracker)                 # Bo1: a public board at every request (belief updates)
            g.tracker.feed_many(g.pending)
            g.pending = []

    def feed(self, room, lines):
        g: Game = room.state
        if g.tracker is None:
            g.pending.extend(lines)
            self._ensure_tracker(room, g)
        else:
            g.tracker.feed_many(lines)
        return g.tracker is not None and room.request is not None and not room.request.get("wait") and not room.ended

    def error(self, room, message):
        g: Game = room.state
        if g is not None and message.startswith("[Invalid choice]"):
            g.rejected = True
            log.warning("%s: %s", room.id, message)

    def _random_legal(self, req):
        from arena.policy import masks as MK
        if req.get("teamPreview"):
            order = list(range(1, len(req["side"]["pokemon"]) + 1))
            self.rng.shuffle(order)
            return "team " + "".join(str(i) for i in order[: req.get("maxChosenTeamSize") or 4])
        legal = MK.legal_choices(req)
        return self.rng.choice(legal) if legal else "default"

    def decide(self, room) -> str:
        import numpy as np
        from arena.policy import masks as MK
        from vgcjax.interop.ps_choice import to_ps_choice
        g: Game = room.state
        self._ensure_tracker(room, g)
        trk = g.tracker
        req = room.request
        if trk.request is not req:
            trk.on_request(req)
        ph = MK.phase_of(req)
        g.decisions += 1
        if g.rejected:                                   # the server refused our last choice: a legal one instead
            g.rejected = False
            g.fallbacks += 1
            return self._random_legal(req)
        t0 = time.time()
        ob, mk = self.agent.observe(trk, g.agent_state)
        a = self.agent.act(ob)
        g.think_s += time.time() - t0
        po = trk.brought_of_pos()
        if ph == "preview":
            if not mk["preview"][a]:
                g.fallbacks += 1
                return self._random_legal(req)
            return to_ps_choice(a, req, po, "preview")
        legal = {MK.canonical_choice(c) for c in MK.legal_choices(req)}
        joint = np.flatnonzero(MK.joint_legal(mk))
        ours = {MK.canonical_choice(to_ps_choice(int(j), req, po, ph)) for j in joint}
        if ours != legal:
            g.mask_mismatch += 1
            if len(g.mismatch_samples) < 3:
                g.mismatch_samples.append(dict(turn=trk.turn, extra=sorted(ours - legal)[:5],
                                               missing=sorted(legal - ours)[:5]))
            log.warning("%s turn %s: mask / request mismatch: extra %s missing %s", room.id, trk.turn,
                        sorted(ours - legal)[:5], sorted(legal - ours)[:5])
        choice = to_ps_choice(a, req, po, ph)
        if MK.canonical_choice(choice) not in legal:
            g.fallbacks += 1
            log.warning("%s: policy choice %r (action %d) not legal: fallback", room.id, choice, a)
            return self._random_legal(req)
        return choice

    async def choose(self, rooms):
        out = []
        for room in rooms:
            try:
                out.append(self.decide(room))
            except Exception as e:                      # this battle's alone: a legal choice, counted
                log.exception("%s: decision failed: %r", room.id, e)
                g = room.state
                if g is not None:
                    g.fallbacks += 1
                out.append(self._random_legal(room.request or {}))
        return out

    def summary(self, room):
        g: Game = room.state
        if g is None:
            return {}
        unk = g.tracker.unknown if g.tracker else []
        return dict(decisions=g.decisions, mask_mismatch=g.mask_mismatch, policy_fallbacks=g.fallbacks,
                    unknown_lines=len(unk), unknown_sample=unk[:5], mismatch_samples=g.mismatch_samples,
                    think_ms=1000 * g.think_s / max(g.decisions, 1),
                    belief=(g.agent_state or {}).get("stats", []))

    def close(self, room):
        pass


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--role", required=True, choices=("accept", "challenge"))
    ap.add_argument("--username", required=True)
    ap.add_argument("--opponent", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--teams", required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--greedy", action="store_true")
    return ap.parse_args()


async def run(a) -> int:
    teams = common.load_teams(a.teams, a.games)
    agent = load_agent(a.policy, a.greedy, a.seed)
    asked = []
    room_team = {}

    def team(fmt):
        row = teams[min(len(asked), len(teams) - 1)]
        asked.append(row)
        return row["packed"]

    def team_of_room(room):
        if room.id not in room_team:
            room_team[room.id] = room.team or (asked[-1]["packed"] if asked else None)
        return room_team[room.id]

    handler = PolicyHandler(agent, team_of_room, seed=a.seed)
    client = ShowdownClient(a.username, None, server=f"127.0.0.1:{a.port}", handler=handler, max_concurrent=1,
                            log_dir=os.path.join(a.log_dir, a.username) if a.log_dir else None, reconnect=False,
                            open_team_sheets=False)
    emitted = 0

    def flush():
        nonlocal emitted
        res = [r for r in client.results if r.series is None]
        for k in range(emitted, len(res)):
            r = res[k]
            row = asked[k] if k < len(asked) else {"id": None, "packed": ""}
            shown = []
            if r.log_path and os.path.exists(r.log_path):
                shown = common.poke_lines(open(r.log_path).read(), r.side or "")
            x = r.extras or {}
            # results.py keeps a fixed set of side keys: the belief summary also goes to stderr (one JSON line)
            print("belief_summary " + json.dumps(dict(room=r.room, player=agent.name, mode=agent.belief,
                                                       **_belief_summary(x.get("belief", [])))),
                  file=sys.stderr, flush=True)
            common.emit(event="game", room=r.room, team_id=row["id"],
                        team_ok=bool(shown) and common.species_match(row["packed"], shown), side=r.side, won=r.won,
                        tie=r.tie, finished=r.finished, turns=r.turns, invalid=r.invalid, unavailable=r.unavailable,
                        fallbacks=r.fallbacks + int(x.get("policy_fallbacks", 0)),
                        unknown_lines=x.get("unknown_lines", 0), unknown_sample=x.get("unknown_sample", []),
                        mask_mismatch=x.get("mask_mismatch", 0), decisions=x.get("decisions", 0),
                        mismatch_samples=x.get("mismatch_samples", []), think_ms=x.get("think_ms", 0.0),
                        player=agent.name, reason=r.reason, belief_mode=agent.belief,
                        belief=_belief_summary(x.get("belief", [])))
        emitted = len(res)

    # compile observe / the policy / the reveal fold before logging in (the first decision would stall otherwise)
    _warm(agent)
    async with client:
        common.emit(event="ready", player=agent.name, **{k: v for k, v in agent.describe().items() if k != "player"})
        try:
            if a.role == "challenge":
                await client.challenge(a.opponent, common.FORMAT, team, n=a.games)
            else:
                await client.accept_challenges(a.opponent, a.games, team, format=common.FORMAT)
        finally:
            flush()
    common.emit(event="done", games=emitted)
    return 0


def _belief_summary(stats):
    """Per game: mean over the opponent's slots of the skeleton entropy / max probability / SP std at the first and
    the last decision, and the fraction of decisions with a dropped update (Belief.overflow)."""
    import math
    if not stats:
        return {}

    def mean(v):
        v = [x for x in v if x is not None and not math.isnan(x)]
        return round(sum(v) / len(v), 4) if v else None
    first, last = stats[0], stats[-1]
    return dict(n=len(stats), turns=last["turn"], entropy0=mean(first["entropy"]), entropy=mean(last["entropy"]),
                pmax0=mean(first["pmax"]), pmax=mean(last["pmax"]), sp_std0=mean(first["sp_std"]),
                sp_std=mean(last["sp_std"]), overflow=round(sum(s["overflow"] for s in stats) / len(stats), 3))


def _warm(agent):
    """One fake decision on a tiny synthetic battle (team preview only) to trigger the compiles."""
    from arena.policy.tracker import Tracker
    trk = Tracker("p1", None, closed_sheets=agent.bo1)
    agent.attach(trk)
    for s in ("p1", "p2"):
        for sp in ("Incineroar", "Rillaboom", "Garchomp", "Amoonguss", "Kingambit", "Dragonite"):
            trk.feed(f"|poke|{s}|{sp}, L50, M|")
    mons = [{"ident": f"p1: {sp}", "details": f"{sp}, L50, M", "condition": "100/100", "active": False,
             "stats": {k: 100 for k in ("atk", "def", "spa", "spd", "spe")}, "moves": ["protect"],
             "baseAbility": "intimidate", "item": "", "ability": "intimidate"}
            for sp in ("Incineroar", "Rillaboom", "Garchomp", "Amoonguss", "Kingambit", "Dragonite")]
    trk.on_request({"teamPreview": True, "maxChosenTeamSize": 4, "side": {"id": "p1", "pokemon": mons}})
    game = agent.new_battle()
    ob, _ = agent.observe(trk, game)
    agent.act(ob)
    if agent.bo1:
        trk.fold_reveals()
    if agent.belief == "full":                           # belief_step on (preview board, preview board): a no-op
        import jax.numpy as jnp
        agent._bel_step(game["bel"], game["prev"], game["prev"], jnp.asarray(0, jnp.int32))


def main() -> int:
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(asctime)s %(name)s %(message)s")
    a = parse_args()
    try:
        return asyncio.run(run(a))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
