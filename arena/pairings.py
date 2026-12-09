"""Fixed, versioned team-pair schedules: every rating against a given opponent plays the same team pairs in the same order.

A rating that draws its own random team pairs mixes the player's strength with how kind its pairs were: the same
parameters rated 1491 +- 41 and 1378 +- 31 on two draws (arena/README.md, ladder smoke). A schedule is a seeded list
of ordered team pairs (team_a, team_b) from one pool; the ladder names one (``"pairings"`` in ladder.json, with the
file's sha256, so the schedule is part of the ladder version). Each pair is played in both seats: game 1 the reference
is p1 with team_a and the subject p2 with team_b, game 2 the subject is p1 with team_a and the reference p2 with team_b
(team_a always belongs to p1, so the two seat-games are the same board with the players swapped). A rating against an
opponent plays the schedule's next unplayed pairs against it, in schedule order (``next_pairs``), so two ratings with
the same number of games against an opponent saw exactly the same boards. After every pair has been played the order
repeats (cycle 2, ...).

File (arena/pairings/<pool>-n<n>-s<seed>.json, schema 1):

    {"schema": 1, "pool": "md_v1", "pool_sha256": "...", "n": 64, "seed": 0, "created": ts,
     "pairs": [["<team_a id>", "<team_b id>"], ...]}

Its id (row key ``pairing``) is ``<pool>-n<n>-s<seed>-<sha256 of the file>[:8]``; a results row played from a schedule
also carries ``pair`` (the index into ``pairs``). Stdlib only.

    python -m arena ladder pairings [--n 64] [--seed 0] [--pool md_v1]   # write the file, attach it to the ladder
"""
from __future__ import annotations

import hashlib
import json
import os
import random

from arena import results

ARENA = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(ARENA, "pairings")
SCHEMA = 1
DEFAULT_N = 64


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pool_path(pool: str) -> str:
    return os.path.join(ARENA, "teams", f"{pool}.jsonl")


def load_pool(pool: str) -> list[dict]:
    return [json.loads(line) for line in open(pool_path(pool)) if line.strip()]


def generate(pool: str, n: int = DEFAULT_N, seed: int = 0) -> dict:
    """``n`` ordered pairs of distinct teams, no unordered pair twice, deterministic in (pool, n, seed)."""
    rows = load_pool(pool)
    ids = [r["id"] for r in rows]
    if n > len(ids) * (len(ids) - 1) // 2:
        raise ValueError(f"pool {pool} has {len(ids)} teams: at most {len(ids) * (len(ids) - 1) // 2} pairs")
    rng = random.Random(int(_sha_bytes(f"pairings|{pool}|{n}|{seed}".encode())[:16], 16))
    seen, pairs = set(), []
    while len(pairs) < n:
        a, b = rng.sample(ids, 2)
        if frozenset((a, b)) in seen:
            continue
        seen.add(frozenset((a, b)))
        pairs.append([a, b])
    return dict(schema=SCHEMA, pool=pool, pool_sha256=_sha_bytes(open(pool_path(pool), "rb").read()), n=n, seed=seed,
                created=results.now(), pairs=pairs)


def default_path(pool: str, n: int, seed: int) -> str:
    return os.path.join(DIR, f"{pool}-n{n}-s{seed}.json")


def write(doc: dict, path: str) -> str:
    """Write the schedule; returns its sha256 (of the file bytes)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    head = {k: v for k, v in doc.items() if k != "pairs"}
    body = ",\n".join("  " + json.dumps(p) for p in doc["pairs"])
    data = (json.dumps(head, indent=1)[:-2] + ',\n "pairs": [\n' + body + "\n ]\n}\n").encode()
    with open(path, "wb") as f:
        f.write(data)
    return _sha_bytes(data)


class Schedule:
    def __init__(self, doc: dict, sha256: str, path: str | None = None):
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"pairings {path}: unknown schema {doc.get('schema')!r}")
        self.doc, self.sha256, self.path = doc, sha256, path
        self.pool = doc["pool"]
        self.pairs = [tuple(p) for p in doc["pairs"]]
        self.id = f"{self.pool}-n{len(self.pairs)}-s{doc.get('seed')}-{sha256[:8]}"
        self._teams = None

    @classmethod
    def load(cls, path: str, sha256: str | None = None) -> "Schedule":
        data = open(path, "rb").read()
        sha = _sha_bytes(data)
        if sha256 is not None and sha != sha256:
            raise ValueError(f"pairings {path}: sha256 {sha[:12]} does not match the ladder's {sha256[:12]}")
        return cls(json.loads(data), sha, path)

    def teams(self) -> dict:
        """team id -> pool row (checked against the pool file)."""
        if self._teams is None:
            rows = {r["id"]: r for r in load_pool(self.pool)}
            missing = sorted({t for p in self.pairs for t in p} - set(rows))
            if missing:
                raise ValueError(f"pairings {self.path}: team ids not in pool {self.pool}: {missing[:3]}")
            self._teams = rows
        return self._teams

    def next_pairs(self, counts: dict, k: int) -> list[int]:
        """The next ``k`` pair indices to play given ``counts`` (pair index -> times already played against this
        opponent): the least-played pairs, in schedule order (so unplayed pairs in order, then the next cycle)."""
        n = len(self.pairs)
        out, c = [], dict(counts)
        for _ in range(k):
            i = min(range(n), key=lambda j: (c.get(j, 0), j))
            out.append(i)
            c[i] = c.get(i, 0) + 1
        return out

    def rows(self, idx: list[int]) -> list[tuple[int, dict, dict]]:
        """(pair index, team_a row, team_b row) for anchors.play_match(pairs=...)."""
        t = self.teams()
        return [(i, t[self.pairs[i][0]], t[self.pairs[i][1]]) for i in idx]


def played_counts(player: str, opponent: str, rows, pairing: str) -> dict:
    """pair index -> times ``player`` has played it against ``opponent`` from schedule ``pairing`` (a pair with at
    least one ok seat-game counts once per two ok games, rounded up)."""
    n: dict = {}
    for r in rows:
        if not r.get("ok") or r.get("pairing") != pairing or r.get("pair") is None:
            continue
        a, b = r["p1"]["player"], r["p2"]["player"]
        if {a, b} == {player, opponent}:
            n[r["pair"]] = n.get(r["pair"], 0) + 1
    return {i: (v + 1) // 2 for i, v in n.items()}
