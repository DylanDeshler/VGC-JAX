"""Build the arena's fixed team pools (arena/teams/*.jsonl): packed teams only, no personal data.

Two pools, both validated afterwards against the local server's Reg M-D validator (see README):

* ``mc_v1``: the ``--n-mc`` most-appearing sheets of data/teams/real_sheets_mc_v1.jsonl (Reg M-C sheets with stat
  points filled from Smogon chaos spreads; every one of the 3211 is also M-D legal under PS dd7a835).
* ``md_v1``: Reg M-D Bo3 open team sheets (data/raw/ps-replays/<month>/gen9championsvgc2026regmdbo3_teams.jsonl) used
  (deduplicated up to slot order, genders, natures and
  stat points) by at least ``--min-players`` distinct players, so no sheet is tied to one person. The scraped sheets carry no stat
  points (open team sheets hide them); each set gets the most common spread of the same species + nature in the M-C
  pool, else of the same species, else none (0 SP). Player names, ratings and replay ids are dropped; nicknames are
  blanked.

Each output line: {"id": <first 12 hex of sha256(packed)>, "packed": ..., "source": ..., "n": <appearances/players>}.
Reads raw data as data only; run with ``python -I arena/build_teams.py``.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def team_id(packed: str) -> str:
    return hashlib.sha256(packed.encode()).hexdigest()[:12]


def sets(packed: str) -> list[list[str]]:
    return [s.split("|") for s in packed.split("]")]


def join(team: list[list[str]]) -> str:
    return "]".join("|".join(f) for f in team)


def blank_nicknames(packed: str) -> str:
    """Drop nicknames: packed NAME|SPECIES has SPECIES blank when the name is the species, so a nicknamed set
    becomes SPECIES|<blank>."""
    team = sets(packed)
    for f in team:
        if f[1]:
            f[0], f[1] = f[1], ""
    return join(team)


def core_key(packed: str) -> tuple:
    """Teams that differ only in slot order, genders, natures or stat points are the same team for the pool."""
    return tuple(sorted((f[0], f[2], f[3], tuple(sorted(f[4].split(",")))) for f in sets(packed)))


def spread_tables(mc_rows):
    by_sn, by_s = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    for row in mc_rows:
        w = int(row.get("n_appearances", 1))
        for f in sets(row["packed"]):
            if len(f) > 6 and f[6]:
                by_sn[(f[0], f[5])][f[6]] += w
                by_s[f[0]][f[6]] += w
    return by_sn, by_s


def fill_sp(packed: str, by_sn, by_s) -> str:
    team = sets(packed)
    for f in team:
        if len(f) > 6 and not f[6]:
            c = by_sn.get((f[0], f[5])) or by_s.get(f[0])
            if c:
                f[6] = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return join(team)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", default=os.path.join(ROOT, "data/teams/real_sheets_mc_v1.jsonl"))
    ap.add_argument("--md-raw", default=os.path.join(
        ROOT, "data/raw/ps-replays/2026-12/gen9championsvgc2026regmdbo3_teams.jsonl"))
    ap.add_argument("--n-mc", type=int, default=48)
    ap.add_argument("--n-md", type=int, default=48)
    ap.add_argument("--min-players", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "arena/teams"))
    a = ap.parse_args()

    mc_rows = [json.loads(line) for line in open(a.mc) if line.strip()]
    for r in mc_rows:
        r["packed"] = blank_nicknames(r["packed"])
    mc_sorted = sorted(mc_rows, key=lambda r: (-int(r.get("n_appearances", 1)), r["sheet_sha256"]))
    mc_out, seen = [], set()
    for r in mc_sorted:
        if len(mc_out) >= a.n_mc:
            break
        p = r["packed"]
        if core_key(p) in seen:
            continue
        seen.add(core_key(p))
        mc_out.append(dict(id=team_id(p), packed=p, source="real_sheets_mc_v1", n=int(r.get("n_appearances", 1))))

    by_sn, by_s = spread_tables(mc_rows)
    players, variants = collections.defaultdict(set), collections.defaultdict(collections.Counter)
    if os.path.exists(a.md_raw):
        for line in open(a.md_raw):
            d = json.loads(line)
            p = blank_nicknames(d["packed"])
            players[core_key(p)].add(d.get("player"))
            variants[core_key(p)][p] += 1
    md_sorted = sorted((k for k in players if len(players[k]) >= a.min_players),
                       key=lambda k: (-len(players[k]), team_id(repr(k))))
    md_out = []
    for k in md_sorted[: a.n_md]:
        p = sorted(variants[k].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        q = fill_sp(p, by_sn, by_s)
        md_out.append(dict(id=team_id(q), packed=q, source="md_bo3_sheets_2026-12+mc_sp_fill", n=len(players[k])))

    os.makedirs(a.out, exist_ok=True)
    for name, rows in (("mc_v1", mc_out), ("md_v1", md_out)):
        if not rows:
            print(f"{name}: no rows (missing input?)")
            continue
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(rows)} teams")


if __name__ == "__main__":
    main()
