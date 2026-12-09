"""arena/results.jsonl: one line per game played on the local server (schema 1).

    {"schema": 1, "ts": "2026-12-08T20:30:01Z", "format": "gen9championsvgc2026regmd", "ps": "dd7a835",
     "match": "<match id>", "room": "battle-gen9championsvgc2026regmd-12", "pool": "md_v1",
     "p1": {"player": "pikapro-sh@0.3.0", "anchor": "pikapro-sh", "version": "pikapro==0.3.0", "team_id": "...",
            "invalid": 0, "unavailable": 0, "fallbacks": 0, "unknown_lines": 0, "team_ok": true},
     "p2": {...},
     "winner": "p1" | "p2" | null, "tie": false, "turns": 7, "ok": true, "note": null}

``player`` is the rating identity (anchor name + library version: a version bump is a new player). ``ok`` is false
when the two sides' reports disagree, a side did not finish, or a team check failed; such games are kept for the
record and skipped by the fit. Policy checkpoints (phase 2, arena/runners/policy_runner.py) use the same schema with
player "ckpt:<run>/<update>", anchor null, version "vgcjax-client", "spec" (the checkpoint spec) and two more side
keys: "mask_mismatch" (decisions whose request masks disagreed with player.js legalOptions) and "decisions"; their
"fallbacks" count the legal choices sent instead of the policy's (a mismatch, an illegal pick, a rejected choice) plus
pikapro's "default" after repeated invalid choices. Anchors leave both keys null. Games played against the reference
ladder (arena/rate.py, arena/ladder.py promote) carry a row key "ladder": the ladder version (r<rev>-<hash>) in force.
"""
from __future__ import annotations

import datetime
import json
import os
from collections.abc import Iterable

SCHEMA = 1
SIDE_KEYS = ("invalid", "unavailable", "fallbacks", "unknown_lines", "team_ok", "mask_mismatch", "decisions")
#: side keys only some runners report, copied only when present (the VGC-Bench runner: vocabulary misses mapped to its
#: unknown entries, mean per-decision latency in ms)
OPTIONAL_SIDE_KEYS = ("vocab_unknown", "decision_ms")


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def merge(c: dict, a: dict, c_meta: dict, a_meta: dict, **common) -> dict:
    """One results row from the challenger's and acceptor's runner ``game`` events for the same room
    (``*_meta``: {"player", "anchor", "version"}). The side each runner reported decides p1/p2."""
    sides = {}
    for ev, meta in ((c, c_meta), (a, a_meta)):
        sides[ev.get("side")] = dict(meta, team_id=ev.get("team_id"), **{k: ev.get(k) for k in SIDE_KEYS},
                                     **{k: ev[k] for k in OPTIONAL_SIDE_KEYS if k in ev})
    ok = set(sides) == {"p1", "p2"} and c.get("room") == a.get("room")
    note = None
    winner = None
    if ok:
        p1_ev = c if c.get("side") == "p1" else a
        p2_ev = a if p1_ev is c else c
        if not (p1_ev.get("finished") and p2_ev.get("finished")):
            ok, note = False, "unfinished"
        elif p1_ev.get("tie") or p2_ev.get("tie"):
            if not (p1_ev.get("tie") and p2_ev.get("tie")):
                ok, note = False, "tie disagreement"
        elif p1_ev.get("won") is True and p2_ev.get("won") is False:
            winner = "p1"
        elif p1_ev.get("won") is False and p2_ev.get("won") is True:
            winner = "p2"
        else:
            ok, note = False, "winner disagreement"
        if ok and not all(sides[s].get("team_ok") for s in ("p1", "p2")):
            ok, note = False, "team check failed"
    else:
        note = "side/room mismatch"
    tie = bool(ok and winner is None)
    return dict(schema=SCHEMA, ts=now(), room=c.get("room"), p1=sides.get("p1"), p2=sides.get("p2"), winner=winner,
                tie=tie, turns=max(int(c.get("turns") or 0), int(a.get("turns") or 0)), ok=ok, note=note, **common)


def append(path: str, rows: Iterable[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("schema") != SCHEMA:
            raise ValueError(f"{path}: unknown schema {r.get('schema')!r}")
        out.append(r)
    return out


def bt_games(rows: Iterable[dict], players: set | None = None) -> list[tuple[str, str, float]]:
    """(p1 player, p2 player, p1's score) for every ok game (optionally only games between ``players``)."""
    out = []
    for r in rows:
        if not r.get("ok"):
            continue
        a, b = r["p1"]["player"], r["p2"]["player"]
        if players is not None and not (a in players and b in players):
            continue
        s = 0.5 if r.get("tie") else (1.0 if r["winner"] == "p1" else 0.0)
        out.append((a, b, s))
    return out


def summary(rows: Iterable[dict]) -> dict:
    """Per ordered pair (p1 player vs p2 player): games, p1 wins, ties, and totals of problems."""
    pairs: dict = {}
    tot = dict(games=0, ok=0, invalid=0, unavailable=0, fallbacks=0, unknown_lines=0, mask_mismatch=0, turns=0)
    for r in rows:
        tot["games"] += 1
        tot["ok"] += bool(r.get("ok"))
        tot["turns"] += int(r.get("turns") or 0)
        for s in ("p1", "p2"):
            for k in ("invalid", "unavailable", "fallbacks", "unknown_lines", "mask_mismatch"):
                tot[k] += int((r.get(s) or {}).get(k) or 0)
        if not r.get("ok"):
            continue
        key = f'{r["p1"]["player"]} vs {r["p2"]["player"]}'
        d = pairs.setdefault(key, dict(games=0, p1_wins=0, ties=0))
        d["games"] += 1
        d["p1_wins"] += r["winner"] == "p1"
        d["ties"] += bool(r.get("tie"))
    tot["mean_turns"] = tot["turns"] / tot["games"] if tot["games"] else 0.0
    return dict(totals=tot, pairs=pairs)
