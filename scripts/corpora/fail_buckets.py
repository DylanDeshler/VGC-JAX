"""Group a replay's failing battles by their first differing state path / event pair (normalised), with counts and an
example index, to find shared root causes.
    python3 scripts/corpora/fail_buckets.py traces/wx/r89_merged_rep [--top 40]
"""
import argparse, collections, json, pathlib, re
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--top", type=int, default=40); a = ap.parse_args()
p = pathlib.Path(a.out)
src = [p / "results.jsonl"] if (p / "results.jsonl").exists() else sorted((p / "partial").glob("partial_w*.jsonl"))
c = collections.Counter(); ex = {}
for f in src:
    for l in open(f):
        r = json.loads(l)
        if r.get("clean") and not r.get("events"):
            continue
        if not r.get("clean"):
            d = r.get("detail")
            if r.get("category") == "STATE" and isinstance(d, list) and d:
                key = "STATE " + re.sub(r"\[\d\]", "[]", d[0][0])
            elif r.get("category") == "DRAW_MISMATCH" and isinstance(d, dict):
                side = "ps_only" if d.get("ps_only") else "engine_only"
                k = (d.get(side) or [[{}]])[0][0]
                key = f"DRAW {side} kind={k.get('kind')} subj={k.get('subject')}"
            else:
                key = f"{r.get('category')}"
        else:
            e = r["events"].get("detail", {})
            key = f"EVENT eng={e.get('engine', [None])[0]}:{(e.get('engine') or [0,0,0,''])[3]} ps={e.get('ps', [None])[0]}:{(e.get('ps') or [0,0,0,''])[3]}"
        c[key] += 1; ex.setdefault(key, r["index"])
for k, n in c.most_common(a.top):
    print(f"{n:4d}  #{ex[k]:<6d} {k}")
