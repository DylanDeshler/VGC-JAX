"""Build tests/fixtures/dash/oracle_events.json.gz (train/dash/protocol_out.py round-trip fixture) from oracle traces
generated with PublicEvents (every expectation comes from PS):

    node oracle/bin/oracle.js gen --n 60 --seed 31 --events --out /tmp/p3_traces/a
    node oracle/bin/oracle.js gen --n 60 --seed 32 --events --teams randdoubles --out /tmp/p3_traces/b
    uv run python tests/fixtures/dash/make_oracle_events.py /tmp/p3_traces/a /tmp/p3_traces/b

Per battle: the PS names of both teams' sheets (packed team name field, else the species), each side's brought order
(sheet index of brought mon b, from the decision projections) and every decision's `events` (oracle/lib/protocol.js
reduce() of the protocol its choices produced).
"""
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from harness.corpus import iter_battles  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_events.json.gz")


def names_of(packed):
    out = []
    for mon in packed.split("]"):
        f = mon.split("|")
        out.append(f[0] or f[1])
    return out


def main(dirs):
    battles = []
    for d in dirs:
        for path in sorted(os.listdir(d)):
            if not path.endswith(".ndjson.zst"):
                continue
            for recs in iter_battles(os.path.join(d, path)):
                h = recs[0]
                teams = h["teams"]
                names = [names_of(t) for t in teams]
                species = [[s["species"] for s in ts] for ts in h["team_sets"]]
                brought = [[-1] * 4, [-1] * 4]
                decs = []
                for r in recs[1:]:
                    if r.get("type") == "final":
                        proj = r["projection"]
                    elif r.get("type") == "decision":
                        proj = r["projection"]
                        decs.append(dict(k=r["k"], turn=r["turn"], events=r["events"]))
                    else:
                        continue
                    for s, side in enumerate(proj["sides"]):
                        for p in side["pokemon"]:
                            if 0 <= p["b"] < 4:
                                brought[s][p["b"]] = int(p["id"].split(":")[1])
                battles.append(dict(battle_id=h["battle_id"], team_source=h["team_source"], names=names,
                                    species=species, brought=brought, decisions=decs))
    with gzip.open(OUT, "wt") as f:
        json.dump(dict(ps_commit=battles and h["ps_commit"], battles=battles), f, separators=(",", ":"))
    n = sum(len(b["decisions"]) for b in battles)
    print(f"{OUT}: {len(battles)} battles, {n} decisions, {os.path.getsize(OUT)} bytes")


if __name__ == "__main__":
    main(sys.argv[1:])
