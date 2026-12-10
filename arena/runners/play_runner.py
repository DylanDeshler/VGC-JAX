"""Play bot (runs in arena-venvs/policy): our policy as an account on the local server that accepts challenges from
humans, several battles at once. Launched by ``python -m arena play`` (arena/play.py), which validates the teams.

    <policy venv>/bin/python -I arena/runners/play_runner.py --policy SPEC [--params FILE] --username NAME
        --port PORT [--host 127.0.0.1] --teams POOL.jsonl --max-battles N --tally TALLY.jsonl [--log-dir DIR]
        [--seed S] [--greedy] [--no-timer]

Decisions are policy_runner.py's PolicyHandler (tracker -> observe -> policy -> to_ps_choice, legality check, random
legal fallback); its per-battle state lives on the room, so concurrent battles stay apart. Challenges: pikapro's
ShowdownClient.accept_challenges (any user, format gen9championsvgc2026regmd, at most N at once; the rest wait); a
challenge in another format, or with custom rules, is rejected (arena/play.py challenge_verdict). Each
accepted battle gets a team drawn from POOL ({"id", "packed", "export"} rows). At the end of a battle the bot appends a row
to TALLY (arena/play.py prints the team it used; the bot cannot chat, see PlayClient.on_pm). Stdout: {"event": "ready" | "game" | "done", ...} lines.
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
import policy_runner as PR  # noqa: E402

from arena.play import challenge_verdict  # noqa: E402
from pikapro.showdown import ShowdownClient  # noqa: E402
from pikapro.showdown.protocol import parse_challenge_pm  # noqa: E402

log = logging.getLogger("arena.play")


class PlayClient(ShowdownClient):
    """Rejects challenges the bot will not play (anything but plain Reg M-D Bo1) and reports every challenge on
    stdout; accepted ones are left to accept_challenges (queued ones wait for a free table)."""

    def __init__(self, *args, max_battles: int = 1, **kw):
        super().__init__(*args, max_concurrent=max_battles, **kw)
        self.max_battles = max_battles

    def on_pm(self, line: str) -> None:
        c = parse_challenge_pm(line)
        if c is None:
            return
        frm, to, fmt = c
        if to != self.user_id or fmt is None or frm == self.user_id:
            return
        verdict, msg = challenge_verdict(fmt, len(self.rooms), self.max_battles)
        # The reason goes to the operator's console only: on a --no-security server every account is unregistered,
        # and Showdown lets unregistered users neither PM nor chat in battle rooms.
        print(json.dumps({"event": "challenge", "from": frm, "format": fmt, "verdict": verdict, "why": msg}),
              flush=True)
        if verdict == "reject":
            self.send_room("", f"/reject {frm}")


class PlayHandler(PR.PolicyHandler):
    def __init__(self, agent, team_of_room, seed, on_close):
        super().__init__(agent, team_of_room, seed=seed)
        self.on_close = on_close

    def close(self, room):
        try:
            self.on_close(room)
        except Exception as e:   # noqa: BLE001 - chat / tally must not break the client
            log.warning("%s: close hook failed: %r", room.id, e)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--params", default=None, help="explicit params / ckpt.msgpack file of the run:<dir> spec")
    ap.add_argument("--username", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--teams", required=True)
    ap.add_argument("--max-battles", type=int, default=4)
    ap.add_argument("--tally", required=True)
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--no-timer", dest="timer", action="store_false")
    return ap.parse_args(argv)


def load_agent(spec: str, params: str | None, greedy: bool, seed: int):
    if params:
        from arena.policy.agent import PolicyAgent
        return PolicyAgent.load(spec[4:].partition("@")[0], params_path=params, greedy=greedy, seed=seed)
    return PR.load_agent(spec, greedy, seed)


async def run(a) -> int:
    pool = [json.loads(x) for x in open(a.teams) if x.strip()]
    by_packed = {r["packed"]: r for r in pool}
    rng = random.Random(a.seed)
    agent = load_agent(a.policy, a.params, a.greedy, a.seed)
    room_team: dict[str, str] = {}
    closed_team: dict[str, str] = {}     # room id -> packed team, for the tally (close() runs before the result lands)

    def team(fmt):
        return rng.choice(pool)["packed"]

    def team_of_room(room):
        if room.id not in room_team and room.team:
            room_team[room.id] = room.team
        return room_team.get(room.id)

    def on_close(room):
        packed = room_team.pop(room.id, None) or room.team
        closed_team[room.id] = packed

    handler = PlayHandler(agent, team_of_room, a.seed, on_close)
    client = PlayClient(a.username, None, server=f"{a.host}:{a.port}", handler=handler, max_battles=a.max_battles,
                        log_dir=a.log_dir, reconnect=True, open_team_sheets=False, timer=a.timer)
    emitted = 0

    def flush():
        nonlocal emitted
        res = [r for r in client.results if r.series is None]
        for r in res[emitted:]:
            x = r.extras or {}
            packed = closed_team.pop(r.room, None)
            row = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), room=r.room, player=agent.name, bot=client.name,
                       opponent=r.opponent, side=r.side, won=r.won, tie=r.tie, finished=r.finished, turns=r.turns,
                       reason=r.reason, team_id=by_packed.get(packed or "", {}).get("id"),
                       decisions=x.get("decisions", 0), fallbacks=r.fallbacks + int(x.get("policy_fallbacks", 0)),
                       mask_mismatch=x.get("mask_mismatch", 0), invalid=r.invalid,
                       think_ms=round(x.get("think_ms", 0.0), 1))
            with open(a.tally, "a") as f:
                f.write(json.dumps(row) + "\n")
            common.emit(event="game", **row)
        emitted = len(res)

    async def watch():
        while True:
            flush()
            await asyncio.sleep(1.0)

    PR._warm(agent)                      # compile before logging in: the first decision would stall otherwise
    async with client:
        common.emit(event="ready", **agent.describe())
        w = asyncio.create_task(watch())
        try:
            await client.accept_challenges(None, 10 ** 9, team, format=common.FORMAT)
        finally:
            w.cancel()
            flush()
    flush()
    common.emit(event="done", games=emitted)
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(asctime)s %(name)s %(message)s")
    a = parse_args(argv)
    try:
        return asyncio.run(run(a))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
