"""train/knowledge.py damage vs PS on real M-D corpus pairs WITHOUT the ability / move filters of
tests/unit/test_knowledge.py (which skips Liquid Voice, Transistor, Dragon's Maw, -ate, Technician ..., multi-hit and
fixed-damage moves). Only effects that change the RPC board in a way our inputs cannot mirror are skipped
(Intimidate / Download / stat-raising switch-ins, Illusion / Imposter / Commander); weather setters are passed to our
calc as the weather and terrain setters as the terrain (what the observation shows). ModifyType / ModifyMove run (as in useMoveInner) so type-changing abilities apply in PS.
Multi-hit: ours divided by its hit average vs PS's single hit.
Usage: PS_ROOT=... NODE_PATH=... uv run python scripts/agent/kn_corpus_unfiltered.py [n] [seed]"""
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests", "unit"))
import test_knowledge_adversarial as A   # noqa: E402
from train import knowledge as KN        # noqa: E402
from vgcjax.data import ids              # noqa: E402

SKIP = {"intimidate", "download", "intrepidsword", "dauntlessshield", "supersweetsyrup", "commander", "illusion",
        "imposter", "zerotohero", "stancechange", "protosynthesis", "quarkdrive", "orichalcumpulse", "hadronengine"}
SETTER = {"drought": "sunnyday", "drizzle": "raindance", "sandstream": "sandstorm", "snowwarning": "snowscape"}
SURGE = {"grassysurge": "grassyterrain", "psychicsurge": "psychicterrain", "electricsurge": "electricterrain",
         "mistysurge": "mistyterrain"}


def cases(n, seed):
    mons = []
    for ln in open(os.path.join(A.ROOT, "data/teams/real_sheets_md_v1.jsonl")):
        mons += json.loads(ln)["packed"].split("]")
        if len(mons) > 20000:
            break
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        a, d = (mons[i].split("|") for i in rng.choice(len(mons), 2, replace=False))
        aa, da = A.to_id(a[3]), A.to_id(d[3])
        if aa in SKIP or da in SKIP or (aa in SETTER and da in SETTER) or (aa in SURGE and da in SURGE):
            continue
        if A.to_id(a[0]) not in ids.SPECIES or A.to_id(d[0]) not in ids.SPECIES:
            continue
        mv = [A.to_id(x) for x in a[4].split(",")]
        mv = [x for x in mv if x in ids.MOVES and KN._T["move_category"][ids.MOVES.index(x)] != ids.CAT_STATUS]
        if not mv:
            continue
        m = mv[rng.integers(len(mv))]
        w = SETTER.get(aa) or SETTER.get(da)
        t = SURGE.get(aa) or SURGE.get(da)
        out.append(dict(attacker="|".join(a), defender="|".join(d), move=m, filler=A.FILLER,
                        **({"weather": w} if w else {}), **({"terrain": t} if t else {})))
    return out


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    cs = cases(n, int(sys.argv[2]) if len(sys.argv) > 2 else 7)
    got = A.ps_probe({"mode": "damage", "cases": [dict(c, roll=0) for c in cs]})
    rel, bad = [], Counter()
    imm_mis = 0
    for c, g in zip(cs, got):
        lo, hi, imm, dhp = A.ours(c)
        hi /= KN.MULTIHIT[ids.MOVES.index(c["move"])]
        ps = g["dmg"] or 0
        if (ps == 0) != imm:
            imm_mis += 1
            bad["imm:" + c["move"]] += 1
            continue
        if ps == 0:
            continue
        r = hi / ps - 1
        rel.append(r)
        if abs(r) > 0.05:
            ab = A.to_id(c["attacker"].split("|")[3])
            bad[f"{c['move']}/{ab}"] += 1
    rel = np.abs(np.asarray(rel))
    print(f"{len(cs)} cases: immunity mismatch {imm_mis / len(cs):.1%}; max-roll median {np.median(rel):.3f}, "
          f"within 5% {np.mean(rel < .05):.1%}, within 20% {np.mean(rel < .2):.1%}, p90 {np.quantile(rel, .9):.3f}")
    print("worst offenders (move/attacker ability: count):", bad.most_common(25))


if __name__ == "__main__":
    main()
