"""Team pool for the observation differential test's hidden-information cases (arena/teams/probe_v1.jsonl).

Every real Reg M-C sheet (data/teams/real_sheets_mc_v1.jsonl, nicknames blanked like arena/build_teams.py) with an
Illusion holder, a weather rock other than Damp Rock or a Terrain Extender, the most-appearing Damp Rock and Light
Clay sheets (--n-common each), and the md_v1 sheets with Greninja-Bond. gen_views.js draws from it with
`--pool md_v1,probe_v1` (docs/design/08-rl-interface.md §4.4: duration extenders, details species, Illusion).

    python -I arena/tools/build_probe_pool.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "arena"))
import build_teams as BT  # noqa: E402

RARE = ("|Illusion|", "|HeatRock|", "|SmoothRock|", "|IcyRock|", "|TerrainExtender|")
COMMON = ("|DampRock|", "|LightClay|")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", default=os.path.join(ROOT, "data/teams/real_sheets_mc_v1.jsonl"))
    ap.add_argument("--md", default=os.path.join(ROOT, "arena/teams/md_v1.jsonl"))
    ap.add_argument("--n-common", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "arena/teams/probe_v1.jsonl"))
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.mc) if x.strip()]
    for r in rows:
        r["packed"] = BT.blank_nicknames(r["packed"])
    rows.sort(key=lambda r: (-int(r.get("n_appearances", 1)), r["sheet_sha256"]))
    out, seen = [], set()

    def add(p, source, n):
        if BT.core_key(p) in seen:
            return False
        seen.add(BT.core_key(p))
        out.append(dict(id=BT.team_id(p), packed=p, source=source, n=n))
        return True
    for r in rows:
        if any(k in r["packed"] for k in RARE):
            add(r["packed"], "real_sheets_mc_v1", int(r.get("n_appearances", 1)))
    for k in COMMON:
        got = 0
        for r in rows:
            if got < a.n_common and k in r["packed"] and add(r["packed"], "real_sheets_mc_v1", int(r.get("n_appearances", 1))):
                got += 1
    for x in open(a.md):
        r = json.loads(x)
        if "Greninja-Bond" in r["packed"]:
            add(r["packed"], r["source"], r["n"])
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"probe_v1: {len(out)} teams -> {a.out}")


if __name__ == "__main__":
    main()
