"""poke-env anchor runner (runs in arena-venvs/pokeenv): one of poke-env's baseline players on the local server.

Contract: see common.py. Policies: random (RandomPlayer), max_base_power (MaxBasePowerPlayer), simple_heuristics
(SimpleHeuristicsPlayer); all have doubles paths. Caveats: poke-env reads plain gen9 data (no Champions overrides) and
MBP / SH never Mega Evolve; RandomPlayer picks among all orders, Megas included.

If the library's own choice code raises (e.g. data it lacks), the runner answers with a random legal order (then
Showdown's ``default``) and counts it in ``fallbacks``, so the battle continues and the count shows the problem.
No password: logs in with a bare /trn on the local --no-security server; the auth URL points nowhere on purpose.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

from poke_env import AccountConfiguration, ServerConfiguration  # noqa: E402
from poke_env.player import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer  # noqa: E402
from poke_env.player.battle_order import BattleOrder, DefaultBattleOrder, DoubleBattleOrder  # noqa: E402
from poke_env.teambuilder import Teambuilder  # noqa: E402

POLICIES = {"random": RandomPlayer, "max_base_power": MaxBasePowerPlayer, "simple_heuristics": SimpleHeuristicsPlayer}


class Schedule(Teambuilder):
    """The k-th team asked for is the k-th game's (games are sequential)."""

    def __init__(self, rows):
        self.rows, self.asked = rows, []

    def yield_team(self):
        row = self.rows[min(len(self.asked), len(self.rows) - 1)]
        self.asked.append(row)
        return row["packed"]


class _RawOrder(BattleOrder):
    """A choice string sent verbatim (poke-env has no order type for a single remaining slot in doubles)."""

    def __init__(self, msg):
        self._msg = msg

    @property
    def message(self) -> str:
        return self._msg


def _commanding_slots(battle):
    """Active slots whose request entry says commanding (Commander's Tatsugiri inside Dondozo)."""
    side = (battle.last_request or {}).get("side", {}).get("pokemon", [])
    return [i for i, m in enumerate(side[:2]) if m.get("commanding")]


def _drop_commanding(battle, order):
    """PS auto-passes a commanding mon before reading the player's choices (sim/side.ts:1322-1328), so a choice for
    that slot overflows ("You sent more choices than unfainted Pokemon"). poke-env still emits one (its move list for
    the slot is empty -> 'default', which is not a pass and so also overflows). Slot a commanding: send only slot b's
    choice; slot b commanding: an explicit trailing 'pass' (choosePass accepts a commanding mon)."""
    cmd = _commanding_slots(battle)
    if not cmd or not isinstance(order, DoubleBattleOrder):
        return order
    strip = lambda o: o.message[len("/choose "):]  # noqa: E731
    if 0 in cmd and 1 in cmd:
        return _RawOrder("/choose pass")
    if 0 in cmd:
        return _RawOrder("/choose " + strip(order.second_order))
    return _RawOrder("/choose " + strip(order.first_order) + ", pass")


def make_player(base, a, schedule):
    class Anchor(base):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.errors = collections.defaultdict(collections.Counter)
            self.n_done = 0

        async def _handle_battle_message(self, split_messages):
            tag = split_messages[0][0].lstrip(">") if split_messages and split_messages[0] else ""
            for m in split_messages[1:]:
                if len(m) > 2 and m[1] == "error":
                    kind = "invalid" if m[2].startswith("[Invalid choice]") else (
                        "unavailable" if m[2].startswith("[Unavailable choice]") else "other_error")
                    self.errors[tag][kind] += 1
            if a.log_dir and tag:
                with open(os.path.join(a.log_dir, f"{tag}.{a.username}.log"), "a") as f:
                    for m in split_messages[1:]:
                        f.write("|".join(m) + "\n")
            await super()._handle_battle_message(split_messages)

        def choose_move(self, battle):
            try:
                return _drop_commanding(battle, super().choose_move(battle))
            except Exception as e:  # the library's own code failed: keep the battle going, count it
                self.errors[battle.battle_tag]["fallbacks"] += 1
                logging.getLogger("arena").warning("choose_move failed (%s: %s); random order", type(e).__name__, e)
                try:
                    return self.choose_random_move(battle)
                except Exception:
                    return DefaultBattleOrder()

        def _battle_finished_callback(self, battle):
            k = self.n_done
            self.n_done += 1
            row = schedule.asked[k] if k < len(schedule.asked) else {"id": None, "packed": ""}
            shown = [p.species for p in battle.team.values()]
            err = self.errors.get(battle.battle_tag, {})
            common.emit(event="game", room=battle.battle_tag, team_id=row["id"],
                        team_ok=common.species_match(row["packed"], shown), side=battle.player_role,
                        won=battle.won, tie=bool(battle.finished and battle.won is None), finished=battle.finished,
                        turns=battle.turn, invalid=err.get("invalid", 0), unavailable=err.get("unavailable", 0),
                        fallbacks=err.get("fallbacks", 0), unknown_lines=0, unknown_sample=[],
                        reason=None if battle.finished else "unfinished")

    return Anchor


def run(a) -> int:
    rows = common.load_teams(a.teams, a.games)
    schedule = Schedule(rows)
    server = ServerConfiguration(f"ws://127.0.0.1:{a.port}/showdown/websocket", "http://127.0.0.1:9/unused")
    cls = make_player(POLICIES[a.policy], a, schedule)
    player = cls(AccountConfiguration(a.username, None), battle_format=common.FORMAT, server_configuration=server,
                 max_concurrent_battles=1, team=schedule, log_level=logging.WARNING)
    t0 = time.time()
    while not player.ps_client.logged_in.is_set():  # the client runs on poke-env's own loop thread
        if time.time() - t0 > 30:
            raise SystemExit("poke-env: not logged in after 30 s")
        time.sleep(0.1)
    common.emit(event="ready")
    if a.role == "challenge":
        asyncio.run(player.send_challenges(a.opponent, a.games))
    else:
        asyncio.run(player.accept_challenges(a.opponent, a.games))
    common.emit(event="done", games=player.n_done)
    return 0


def main() -> int:
    a = common.parse_args(tuple(POLICIES))
    if a.log_dir:
        os.makedirs(a.log_dir, exist_ok=True)
    try:
        return run(a)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
