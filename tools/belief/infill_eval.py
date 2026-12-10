"""Offline check of the Belief v3 prior: a fuzzy, team-conditioned lookup over a set library with infill, scored on
held-out teams against the current design (top-K skeleton list per species + hard masks on reveals).

No engine, no damage evidence: this measures the prior / reveal-conditioning half of the belief only (what a battle
reveals: team preview, then moves, the item, the ability). SP spreads in the corpus are imputed from Smogon chaos given
(species, nature) (tools/datagen/teams/real_sheets.py), so they are not scored here; v3 infills them from that table.

    python3 tools/belief/infill_eval.py [--test_frac 0.2] [--k 16] [--alpha 0.5] [--beta 0.7]

Methods (each gives, per held-out mon and reveal level, distributions over item / ability / nature and a probability
for every candidate move):
  skel16   current design: the K most frequent (item, ability, nature, 4 moves) skeletons of the species in the train
           split, weights ~ count; reveals mask inconsistent skeletons (all masked -> keep the previous weights)
  species  every train set of the species, weights ~ n_appearances ** alpha; reveals filter softly (eps)
  infill   species + team match: weight x exp(beta x |shared teammates|); reveals filter softly; then each field's
           distribution is the weighted field marginal over consistent sets, backed off to the species marginal
           (so a revealed move never seen with the rest still leaves the other fields well defined)
Metrics on fields still hidden at that reveal level: P(true value), top-1 accuracy, and for moves the mean P(true move)
over the unrevealed true moves and recall of the top-(4 - #revealed) predicted moves.
"""
import argparse
import collections
import hashlib
import json
import math

import numpy as np

EPS = 1e-3
LAM = 0.1


def parse(path):
    teams = []
    for ln in open(path):
        d = json.loads(ln)
        mons = []
        for m in d["packed"].split("]"):
            f = m.split("|")
            sp = (f[1] or f[0]).split("-Mega")[0]
            mons.append(dict(species=sp, item=f[2], ability=f[3], moves=tuple(sorted(f[4].split(","))), nature=f[5]))
        teams.append(dict(mons=mons, w=float(d.get("n_appearances", 1)), sha=d["sheet_sha256"]))
    return teams


def split(teams, frac):
    test = [t for t in teams if int(hashlib.sha256(t["sha"].encode()).hexdigest()[:8], 16) / 2**32 < frac]
    train = [t for t in teams if int(hashlib.sha256(t["sha"].encode()).hexdigest()[:8], 16) / 2**32 >= frac]
    return train, test


class Library:
    def __init__(self, train, alpha):
        self.by_sp = collections.defaultdict(list)
        self.teams = train
        for ti, t in enumerate(train):
            sps = [m["species"] for m in t["mons"]]
            t["by_sp"] = {m["species"]: m for m in t["mons"]}
            for i, m in enumerate(t["mons"]):
                mates = frozenset(sps[:i] + sps[i + 1:])
                self.by_sp[m["species"]].append((m, mates, t["w"] ** alpha, t["w"], ti))
        self.skel = {}

    def skeletons(self, sp, k):
        if (sp, k) not in self.skel:
            c = collections.Counter()
            for m, _, _, w, _ in self.by_sp.get(sp, []):
                c[(m["item"], m["ability"], m["nature"], m["moves"])] += w
            self.skel[(sp, k)] = c.most_common(k)
        return self.skel[(sp, k)]


def consistent(m, rev):
    ok = True
    for f in ("item", "ability"):
        if f in rev and m[f] != rev[f]:
            ok = False
    if any(x not in m["moves"] for x in rev.get("moves", ())):
        ok = False
    return ok


def dists_from_sets(sets):
    """sets: list of ((item, ability, nature, moves), weight) -> field distributions."""
    tot = sum(w for _, w in sets) or 1.0
    d = {f: collections.Counter() for f in ("item", "ability", "nature", "move")}
    for (it, ab, na, mv), w in sets:
        d["item"][it] += w / tot
        d["ability"][ab] += w / tot
        d["nature"][na] += w / tot
        for x in mv:
            d["move"][x] += w / tot
    return d


def method_skel(lib, mon, mates, rev, k):
    sk = lib.skeletons(mon["species"], k)
    if not sk:
        return None
    keep = [(s, w) for s, w in sk if consistent(dict(item=s[0], ability=s[1], nature=s[2], moves=s[3]), rev)]
    return dists_from_sets(keep or sk)


def mate_consistency(lib, ti, mate_revs, gamma):
    """Team-level evidence: how well library team ti's mons explain the opponent's teammates' reveals
    (exp(-gamma x #contradicted reveals), exp(+0.5 gamma x #confirmed) per teammate of the same species)."""
    t = lib.teams[ti]["by_sp"]
    s = 0.0
    for sp, rv in mate_revs:
        m = t.get(sp)
        if m is None or not rv:
            continue
        for f in ("item", "ability"):
            if f in rv:
                s += 0.5 if m[f] == rv[f] else -1.0
        for x in rv.get("moves", ()):
            s += 0.5 if x in m["moves"] else -1.0
    return math.exp(gamma * s)


def method_lookup(lib, mon, mates, rev, beta, team, mate_revs=(), gamma=0.0, clause=False):
    rows = lib.by_sp.get(mon["species"], [])
    if not rows:
        return None
    taken = {rv["item"] for _, rv in mate_revs if rv.get("item")} if clause else set()
    sets, base = [], []
    for m, mm, w, _, ti in rows:
        wt = w * (math.exp(beta * len(mm & mates)) if team else 1.0)
        if gamma:
            wt *= mate_consistency(lib, ti, mate_revs, gamma)
        if m["item"] in taken:                  # Item Clause: a teammate already holds it
            wt *= EPS
        key = (m["item"], m["ability"], m["nature"], m["moves"])
        base.append((key, w))
        sets.append((key, wt * (1.0 if consistent(m, rev) else EPS)))
    d = dists_from_sets(sets)
    if team:                                   # back off to the species marginal (infill of unseen combinations)
        b = dists_from_sets([(k, w) for k, w in base if k[0] not in taken])
        lam = LAM
        for f in d:
            for x in set(d[f]) | set(b[f]):
                d[f][x] = (1 - lam) * d[f].get(x, 0.0) + lam * b[f].get(x, 0.0)
    return d


def score(d, mon, rev, acc):
    for f in ("item", "ability", "nature"):
        if f in rev:
            continue
        p = d[f].get(mon[f], 0.0)
        acc[f + "_p"].append(p)
        acc[f + "_top1"].append(float(max(d[f], key=d[f].get) == mon[f]) if d[f] else 0.0)
    hidden = [x for x in mon["moves"] if x not in rev.get("moves", ())]
    if hidden:
        acc["move_p"].append(np.mean([min(d["move"].get(x, 0.0), 1.0) for x in hidden]))
        cand = [x for x in sorted(d["move"], key=d["move"].get, reverse=True) if x not in rev.get("moves", ())]
        acc["move_recall"].append(len(set(cand[:len(hidden)]) & set(hidden)) / len(hidden))


LEVELS = (("preview only", 0, False, False), ("1 move", 1, False, False), ("2 moves", 2, False, False),
          ("2 moves + item", 2, True, False), ("3 moves + item + ability", 3, True, True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", default="data/teams/real_sheets_md_v1.jsonl")
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.7)
    ap.add_argument("--gamma", type=float, default=1.0, help="team-level reveal evidence strength")
    ap.add_argument("--lam", type=float, default=0.1, help="species-marginal backoff weight")
    ap.add_argument("--max_test", type=int, default=1500, help="held-out teams scored")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    global LAM
    LAM = a.lam
    train, test = split(parse(a.sheets), a.test_frac)
    lib = Library(train, a.alpha)
    rng = np.random.default_rng(a.seed)
    test = [test[i] for i in rng.permutation(len(test))[: a.max_test]]
    print(f"train teams {len(train)}, held-out teams scored {len(test)}")
    methods = {"skel16": lambda m, mates, rev, mr: method_skel(lib, m, mates, rev, a.k),
               "infill": lambda m, mates, rev, mr: method_lookup(lib, m, mates, rev, a.beta, True),
               "+clause": lambda m, mates, rev, mr: method_lookup(lib, m, mates, rev, a.beta, True, mr, 0.0, True),
               "+team": lambda m, mates, rev, mr: method_lookup(lib, m, mates, rev, a.beta, True, mr, a.gamma, True)}
    exact_in_skel = []
    for name, nmv, it, ab in LEVELS:
        accs = {k: collections.defaultdict(list) for k in methods}
        for t in test:
            sps = [m["species"] for m in t["mons"]]
            revs = []
            for mon in t["mons"]:
                mv = list(mon["moves"])
                rng.shuffle(mv)
                rev = {"moves": tuple(mv[:nmv])}
                if it:
                    rev["item"] = mon["item"]
                if ab:
                    rev["ability"] = mon["ability"]
                revs.append(rev)
            for i, mon in enumerate(t["mons"]):
                mates = frozenset(sps[:i] + sps[i + 1:])
                rev = revs[i]
                mate_revs = [(sps[j], revs[j]) for j in range(len(sps)) if j != i]
                if nmv == 0 and not it:
                    sk = lib.skeletons(mon["species"], a.k)
                    exact_in_skel.append(any(s == (mon["item"], mon["ability"], mon["nature"], mon["moves"])
                                             for s, _ in sk))
                for k, fn in methods.items():
                    d = fn(mon, mates, rev, mate_revs)
                    if d is not None:
                        score(d, mon, rev, accs[k])
        print(f"\n== {name}")
        for k in methods:
            r = {m: np.mean(v) for m, v in accs[k].items()}
            print(f"  {k:8s} " + "  ".join(f"{m} {r[m]:.3f}" for m in ("item_p", "item_top1", "ability_p", "nature_p",
                                                                         "nature_top1", "move_p", "move_recall")
                                            if m in r))
    print(f"\nexact (item, ability, nature, moves) set inside the top-{a.k} skeletons: {np.mean(exact_in_skel):.1%}")


if __name__ == "__main__":
    main()
