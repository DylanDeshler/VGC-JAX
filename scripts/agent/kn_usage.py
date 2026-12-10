"""M-D usage of the abilities / items / moves the knowledge calc mishandles: share of team sheets (weighted by
n_appearances) that carry at least one mon with each. Usage: uv run python scripts/agent/kn_usage.py [name ...]"""
import json
import re
import sys
from collections import Counter

to_id = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())   # noqa: E731
ab, it, mv, sp = Counter(), Counter(), Counter(), Counter()
W = 0
for ln in open("data/teams/real_sheets_md_v1.jsonl"):
    r = json.loads(ln)
    w = r.get("n_appearances", 1)
    W += w
    seen = set()
    for m in r["packed"].split("]"):
        f = m.split("|")
        if len(f) < 6:
            continue
        seen |= {("a", to_id(f[3])), ("i", to_id(f[2])), ("s", to_id(f[0]))}
        seen |= {("m", to_id(x)) for x in f[4].split(",")}
    for k, v in seen:
        {"a": ab, "i": it, "m": mv, "s": sp}[k][v] += w
names = sys.argv[1:]
if names:
    for n in names:
        n = to_id(n)
        hit = False
        for lab, c in (("ability", ab), ("item", it), ("move", mv), ("species", sp)):
            if c[n]:
                hit = True
                print(f"{lab:8s} {n:18s} {100 * c[n] / W:5.1f}% of teams")
        if not hit:
            print(f"-        {n:18s}   0.0%")
else:
    for lab, c in (("ability", ab), ("item", it), ("move", mv), ("species", sp)):
        print(lab, [(k, round(100 * v / W, 1)) for k, v in c.most_common(45)])
