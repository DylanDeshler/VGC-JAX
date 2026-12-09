"""Shared by the anchor runner scripts (run inside the anchors' own venvs: stdlib only here).

Runner contract (arena/anchors.py drives it):

    <venv>/bin/python -I arena/runners/<lib>_runner.py --policy P --role accept|challenge --username ME
        --opponent THEM --port PORT --teams FILE --games N [--seed S] [--log-dir DIR]

``--teams`` is a JSONL file of {"id", "packed"}, one line per game, in game order (games are sequential, so the k-th
team the library asks for is the k-th game's). Stdout carries one JSON object per line:

    {"event": "ready"}                                   logged in (an acceptor is ready for challenges)
    {"event": "game", "room", "team_id", "team_ok", "side", "won", "tie", "finished", "turns", "invalid",
     "unavailable", "fallbacks", "unknown_lines", "reason"}
    {"event": "done", "games": N}

``team_ok`` checks the k-th team against the species the room showed for our side (|poke| lines / the library's own
team view), so an order slip cannot silently mislabel a game.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

FORMAT = "gen9championsvgc2026regmd"


def to_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def emit(**kw) -> None:
    sys.stdout.write(json.dumps(kw) + "\n")
    sys.stdout.flush()


def parse_args(policies) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, choices=policies)
    ap.add_argument("--role", required=True, choices=("accept", "challenge"))
    ap.add_argument("--username", required=True)
    ap.add_argument("--opponent", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--teams", required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", default=None)
    return ap.parse_args()


def load_teams(path: str, n: int):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if len(rows) < n:
        raise SystemExit(f"--teams {path}: {len(rows)} teams for {n} games")
    return rows[:n]


def team_species(packed: str) -> set:
    """Species ids of a packed team (NAME|SPECIES|...: SPECIES blank when the name is the species)."""
    out = set()
    for s in packed.split("]"):
        f = s.split("|")
        out.add(to_id(f[1] or f[0]))
    return out


def species_match(packed: str, shown) -> bool:
    """Whether the species shown for our side (``shown``: names as in |poke| or a library's team view) are the packed
    team's. Formes hidden at team preview (``Urshifu-*``) and Megas compare by prefix."""
    want = team_species(packed)
    got = {re.sub(r"mega[xyz]?$", "", to_id(s.split(",")[0].replace("-*", ""))) for s in shown}
    if len(got) != len(want):
        return False
    return all(any(w.startswith(g) or g.startswith(w) for w in want) for g in got)


def poke_lines(log_text: str, side: str):
    """Species of ``side``'s |poke| lines in a battle log."""
    out = []
    for line in log_text.splitlines():
        if line.startswith(f"|poke|{side}|"):
            out.append(line.split("|")[3])
    return out
