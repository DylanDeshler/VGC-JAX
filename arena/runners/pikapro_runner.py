"""pikapro anchor runner (runs in arena-venvs/pikapro): one of pikapro's built-in policies on the local server.

Contract: see common.py. Policies: random, max_base_power, simple_heuristics (pikapro.rl baselines; they read
pikapro's Champions data and Mega Evolve). Plays through pikapro.showdown.ShowdownClient + SessionHandler, which
rebuilds the battle from the room's protocol; ``unknown_lines`` counts protocol lines pikapro could not read.
"""
from __future__ import annotations

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

from pikapro.showdown import ShowdownClient  # noqa: E402
from pikapro.showdown.handlers import BUILTIN_POLICIES, SessionHandler  # noqa: E402


async def run(a) -> int:
    teams = common.load_teams(a.teams, a.games)
    asked = []

    def team(fmt):
        row = teams[min(len(asked), len(teams) - 1)]
        asked.append(row)
        return row["packed"]

    handler = SessionHandler(a.policy, seed=a.seed)
    client = ShowdownClient(a.username, None, server=f"127.0.0.1:{a.port}", handler=handler, max_concurrent=1,
                            log_dir=os.path.join(a.log_dir, a.username) if a.log_dir else None, reconnect=False)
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
            common.emit(event="game", room=r.room, team_id=row["id"],
                        team_ok=bool(shown) and common.species_match(row["packed"], shown), side=r.side, won=r.won,
                        tie=r.tie, finished=r.finished, turns=r.turns, invalid=r.invalid, unavailable=r.unavailable,
                        fallbacks=r.fallbacks, unknown_lines=r.extras.get("unknown_lines", 0),
                        unknown_sample=r.extras.get("unknown_sample", []), reason=r.reason)
        emitted = len(res)

    async with client:
        common.emit(event="ready")
        try:
            if a.role == "challenge":
                await client.challenge(a.opponent, common.FORMAT, team, n=a.games)
            else:
                await client.accept_challenges(a.opponent, a.games, team, format=common.FORMAT)
        finally:
            flush()
    common.emit(event="done", games=emitted)
    return 0


def main() -> int:
    a = common.parse_args(BUILTIN_POLICIES)
    try:
        return asyncio.run(run(a))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
