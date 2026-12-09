"""Reference ladder: rated, frozen players with FIXED ratings, so arena Elo stays comparable as policies get stronger.

The six external anchors fix the bottom of the scale (arena/anchor_ratings.json, pikapro-random at 1000). Elo is only
informative where expected scores are roughly 10-90 %: a policy that beats every anchor ~100 % gets a prior-dominated
rating with a huge SE. The ladder adds frozen policy checkpoints as further references ("rungs") above the anchors.
Every rung's rating is fitted once, with all existing ladder ratings held fixed, and then never moves: adding a rung
needs only its own match set, and every number reported against an older ladder version stays valid.

    python -m arena ladder                      # print the ladder (players, ratings, SE, games, provenance)
    python -m arena ladder --check              # free refit of every ladder game: how far the fixed ratings drift
    python -m arena ladder init                 # (re)build arena/ladder.json from anchor_ratings.json (rev 0)
    python -m arena ladder pairings [--n 64]    # write a team-pair schedule and attach it to the ladder (rev + 1)
    python -m arena promote run:runs/x@4000     # play the nearest references, fit with the ladder fixed, freeze

File (arena/ladder.json, schema 1; ``--ladder`` / env ARENA_LADDER select another):

    {"schema": 1, "rev": 0, "origin": {"pikapro-random@0.3.0": 1000.0}, "format": ..., "ps": "dd7a835",
     "pool": "md_v1", "created": ts,
     "players": {
       "pikapro-sh@0.3.0": {"kind": "anchor", "anchor": "pikapro-sh", "version": "pikapro==0.3.0", "elo": 1681.0,
                            "se": 37.3, "games": 500, "added": ts, "source": "anchor_ratings.json <ts>"},
       "ckpt:mock_run-u150-1a2b3c4d/150": {"kind": "ckpt", "store_dir": "mock_run-u150-1a2b3c4d", "update": 150,
                            "run_id": "mock_run", "run_dir": "runs/mock_run", "config_sha256": ...,
                            "params_sha256": ..., "elo": 1420.3, "se": 31.0, "games": 160, "vs": {...},
                            "added": ts, "ladder_version": "r0-...", "results": "arena/results.jsonl"}}}

plus ``"pairings": {"file": "pairings/md_v1-n64-s0.json", "sha256": ..., "id": "md_v1-n64-s0-<sha8>"}``: the fixed
team-pair schedule (arena/pairings.py) every game against a reference is played from (``play_ref``: the next pairs
the player has not played against that reference, both seats each). The ladder version is
``r<rev>-<sha256 of the canonical JSON>[:8]`` (so it covers the schedule's sha256); every results row played against
the ladder records it (row key ``ladder``), plus ``pairing`` and ``pair``, and ratings are reported with it.

Uncertainty (``fit_rating``): ``se`` is the analytic SE of the penalised fit (independent games); ``se_boot`` resamples
the player's team-pair clusters (the two seat-games of one pair against one reference) with replacement (N_BOOT
resamples, seeded) and refits each with the ladder fixed; ``se_used = max(se_boot, se)`` drives the stopping rule
and the promotion SE check.

Rung checkpoints are copied into an arena-managed store (env ARENA_LADDER_STORE, default <workspace>/arena-ladder-store
next to arena-venvs and ps-server), one directory per rung with config.json, params_<u>.msgpack and provenance.json;
the params sha256 is checked before every use, so a rung cannot change under the ladder. Its spec is
``run:<store>/<store_dir>@<u>`` and its player identity ``ckpt:<store_dir>/<u>``.

Stdlib + numpy (the checkpoints' own processes run under scripts/memguard.sh via arena.anchors).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys

import numpy as np

from arena import anchors, calibrate, elo, pairings, results, server

ARENA = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LADDER = os.path.join(ARENA, "ladder.json")
SCHEMA = 1

#: promotion: pooled score vs the K nearest references must lie in BAND, the fitted SE at most MAX_SE, and the rung at
#: least MIN_GAP Elo from every existing reference. ``rate`` offers promotion when also within OFFER_MARGIN of the top.
PROMO_BAND = (0.40, 0.90)
PROMO_K = 2
PROMO_MAX_SE = 60.0
PROMO_MIN_GAP = 25.0
OFFER_MARGIN = 150.0
#: team-pair cluster bootstrap: resamples and seed (fit_rating)
N_BOOT = 200
BOOT_SEED = 0


def ladder_path(path: str | None = None) -> str:
    return path or os.environ.get("ARENA_LADDER") or DEFAULT_LADDER


def store_root(path: str | None = None) -> str:
    return path or os.environ.get("ARENA_LADDER_STORE") or os.path.join(server.WORKSPACE, "arena-ladder-store")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def version_of(doc: dict) -> str:
    """``r<rev>-<hash>``: the hash of the canonical JSON of the whole ladder document."""
    canon = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return f"r{doc.get('rev', 0)}-{hashlib.sha256(canon.encode()).hexdigest()[:8]}"


class Ladder:
    def __init__(self, doc: dict, path: str | None = None, store: str | None = None):
        if doc.get("schema") != SCHEMA:
            raise ValueError(f"ladder {path}: unknown schema {doc.get('schema')!r}")
        self.doc, self.path, self.store = doc, path, store_root(store)

    # ---- io
    @classmethod
    def load(cls, path: str | None = None, store: str | None = None) -> "Ladder":
        p = ladder_path(path)
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} missing: python -m arena ladder init")
        return cls(json.load(open(p)), p, store)

    def save(self, path: str | None = None) -> None:
        p = path or self.path
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.doc, f, indent=1)
            f.write("\n")
        os.replace(tmp, p)
        self.path = p

    @classmethod
    def from_anchor_ratings(cls, ratings_path: str = calibrate.RATINGS, store: str | None = None) -> "Ladder":
        d = json.load(open(ratings_path))
        players = {}
        for p, v in d["ratings"].items():
            players[p] = dict(kind="anchor", anchor=v["anchor"], version=v["version"], elo=v["elo"], se=v["se"],
                              games=v["games"], added=d["ts"], source=f"anchor_ratings.json {d['ts']}")
        doc = dict(schema=SCHEMA, rev=0, origin=d["fixed"], format=d["format"], ps=d["ps"],
                   pool=(d.get("pools") or ["md_v1"])[0], created=results.now(), players=players)
        return cls(doc, None, store)

    # ---- views
    @property
    def version(self) -> str:
        return version_of(self.doc)

    @property
    def players(self) -> dict:
        return self.doc["players"]

    def ratings(self) -> dict:
        return {p: float(v["elo"]) for p, v in self.players.items()}

    def top(self) -> tuple[str, float]:
        r = self.ratings()
        p = max(r, key=r.get)
        return p, r[p]

    def nearest(self, est: float, k: int, among=None) -> list[str]:
        """The k references closest in rating to ``est`` (optionally only those in ``among``)."""
        r = {p: x for p, x in self.ratings().items() if among is None or p in among}
        return sorted(r, key=lambda p: (abs(r[p] - est), p))[:k]

    def playable(self, player: str) -> bool:
        """Whether this machine can play ``player``: an anchor needs its library's venv (arena/README.md, Setup)."""
        e = self.players[player]
        if e["kind"] != "anchor" or e["anchor"] not in anchors.ANCHORS:
            return e["kind"] != "anchor"
        lib = anchors.ANCHORS[e["anchor"]][0]
        return os.path.exists(os.path.join(anchors.VENVS, lib, "bin", "python"))

    def spec(self, player: str, verify: bool = True) -> str:
        """The arena spec that plays ``player``: the anchor's name, or the rung's frozen store copy (sha checked)."""
        e = self.players[player]
        if e["kind"] == "anchor":
            return e["anchor"]
        d = os.path.join(self.store, e["store_dir"])
        params = os.path.join(d, f"params_{e['update']}.msgpack")
        if verify:
            if not os.path.exists(params):
                raise FileNotFoundError(f"rung {player}: {params} missing (copy the ladder store, ARENA_LADDER_STORE)")
            if sha256_file(params) != e["params_sha256"]:
                raise ValueError(f"rung {player}: {params} does not match the ladder's params_sha256")
        return f"run:{d}@{e['update']}"

    @property
    def schedule(self) -> "pairings.Schedule | None":
        """The ladder's team-pair schedule (sha256 checked), or None for a ladder without one (random pairs)."""
        pr = self.doc.get("pairings")
        if not pr:
            return None
        if getattr(self, "_schedule", None) is None:
            self._schedule = pairings.Schedule.load(os.path.join(ARENA, pr["file"]), pr["sha256"])
            if self._schedule.pool != self.doc.get("pool"):
                raise ValueError(f"pairings {pr['file']} are for pool {self._schedule.pool}, the ladder's is "
                                 f"{self.doc.get('pool')}")
        return self._schedule

    def attach_pairings(self, path: str) -> str:
        """Make ``path`` (an arena/pairings file) the ladder's schedule; bumps rev. Returns the new version."""
        sch = pairings.Schedule.load(path)
        self.doc["pairings"] = dict(file=os.path.relpath(os.path.abspath(path), ARENA), sha256=sch.sha256, id=sch.id)
        self.doc["rev"] = int(self.doc.get("rev", 0)) + 1
        self._schedule = None
        return self.version

    def add_rung(self, player: str, entry: dict) -> str:
        """Freeze a new rung (its rating is never refitted); bumps rev. Returns the new version."""
        if player in self.players:
            raise ValueError(f"{player} is already on the ladder")
        self.doc["players"][player] = dict(entry, kind="ckpt")
        self.doc["rev"] = int(self.doc.get("rev", 0)) + 1
        return self.version


# ---- the store
def resolve_run_spec(spec: str) -> tuple[str, int, str]:
    """run:<dir>[@<u>] -> (run dir, update, params path), the files arena/policy/agent.py would load."""
    if not spec.startswith("run:"):
        raise ValueError(f"{spec!r}: only run:<dir>[@<update>] checkpoints can be promoted")
    run, _, upd = spec[4:].partition("@")
    cands = {}
    for f in glob.glob(os.path.join(run, "params_*.msgpack")) + glob.glob(os.path.join(run, "elo", "params_*.msgpack")):
        cands.setdefault(int(re.findall(r"params_(\d+)", os.path.basename(f))[0]), f)  # run dir first, then elo/
    if not cands:
        raise FileNotFoundError(f"no params_*.msgpack in {run} or {run}/elo")
    u = int(upd) if upd else max(cands)
    if u not in cands:
        raise FileNotFoundError(f"params_{u}.msgpack not in {run} or {run}/elo")
    return run, u, cands[u]


def freeze(spec: str, store: str | None = None) -> dict:
    """Copy a checkpoint into the ladder store (idempotent: content-addressed by the params sha256).

    Returns the provenance: store_dir, update, run_id, run_dir, config_sha256, params_sha256, player, spec."""
    run, u, params = resolve_run_spec(spec)
    cfg = os.path.join(run, "config.json")
    if not os.path.exists(cfg):
        raise FileNotFoundError(f"{cfg} missing")
    psha, csha = sha256_file(params), sha256_file(cfg)
    run_id = os.path.basename(os.path.normpath(run))
    store_dir = f"{run_id}-u{u}-{psha[:8]}"
    root = store_root(store)
    d = os.path.join(root, store_dir)
    prov = dict(store_dir=store_dir, update=u, run_id=run_id, run_dir=anchors.record_path(os.path.abspath(run)),
                config_sha256=csha, params_sha256=psha,
                source_params=anchors.record_path(os.path.abspath(params)))
    if not os.path.exists(os.path.join(d, "provenance.json")):
        os.makedirs(d, exist_ok=True)
        shutil.copyfile(cfg, os.path.join(d, "config.json"))
        shutil.copyfile(params, os.path.join(d, f"params_{u}.msgpack"))
        with open(os.path.join(d, "provenance.json"), "w") as f:
            json.dump(dict(prov, frozen=results.now()), f, indent=1)
    if sha256_file(os.path.join(d, f"params_{u}.msgpack")) != psha:
        raise ValueError(f"{d}: stored params differ from {params}")
    spec_frozen = f"run:{d}@{u}"
    return dict(prov, player=anchors.ckpt_player(spec_frozen), spec=spec_frozen)


# ---- rating against the ladder
def player_games(player: str, rows, refs) -> list[tuple[str, str, float]]:
    """(a, b, score of a) for the ok games of ``player`` against a reference in ``refs``."""
    mine = [r for r in rows if r.get("ok") and player in (r["p1"]["player"], r["p2"]["player"])]
    return [g for g in results.bt_games(mine) if (g[0] == player and g[1] in refs) or (g[1] == player and g[0] in refs)]


def per_opponent(player: str, games) -> dict:
    per: dict = {}
    for a, b, s in games:
        opp, sc = (b, s) if a == player else (a, 1.0 - s)
        d = per.setdefault(opp, dict(games=0, score=0.0))
        d["games"] += 1
        d["score"] += sc
    for d in per.values():
        d["score"] = d["score"] / d["games"]
    return per


def fit_against(player: str, games, ratings: dict) -> dict:
    """``player``'s rating with every reference held fixed (elo.fit_with_fixed)."""
    f = elo.fit_with_fixed(games, ratings)
    return dict(elo=f["ratings"][player], se=f["se"][player], games=len(games))


def player_clusters(player: str, rows, refs) -> list[tuple[str, tuple, float, int]]:
    """``player``'s ok games against references in ``refs``, grouped into team-pair clusters per opponent:
    [(opponent, key, score, games)]. Key: (pairing id, pair index) for scheduled rows; else the unordered set of the
    two team ids (a random-pair match plays one pair in both seats); else the row itself."""
    cl: dict = {}
    for i, r in enumerate(rows):
        if not r.get("ok"):
            continue
        a, b = r["p1"]["player"], r["p2"]["player"]
        if not ((a == player and b in refs) or (b == player and a in refs)):
            continue
        opp = b if a == player else a
        s = 0.5 if r.get("tie") else float((r["winner"] == "p1") == (a == player))
        if r.get("pair") is not None:
            key = ("pair", r.get("pairing"), r["pair"])
        elif r["p1"].get("team_id") and r["p2"].get("team_id"):
            key = ("teams", tuple(sorted((r["p1"]["team_id"], r["p2"]["team_id"]))))
        else:
            key = ("row", i)
        c = cl.setdefault((opp, key), [0.0, 0])
        c[0] += s
        c[1] += 1
    return [(o, k, v[0], v[1]) for (o, k), v in cl.items()]


def bootstrap(clusters, ratings: dict, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Team-pair cluster bootstrap of a single player's rating with the ladder fixed.

    Resamples the clusters (all opponents pooled) with replacement ``n_boot`` times, refits each resample
    (elo.fit_one, vectorised over resamples) and returns the point fit (elo, analytic se, identical to
    fit_with_fixed) and se_boot: the std of the resampled ratings times sqrt(M / (M - 1)) (M clusters; the usual
    small-sample correction). One cluster: se_boot = inf."""
    opps = sorted({c[0] for c in clusters})
    oi = {o: j for j, o in enumerate(opps)}
    refs = np.array([ratings[o] for o in opps])
    M = len(clusters)
    w = np.zeros((M, len(opps)))
    n = np.zeros((M, len(opps)))
    for m, (o, _, s, g) in enumerate(clusters):
        w[m, oi[o]], n[m, oi[o]] = s, g
    est, se = elo.fit_one(refs, w.sum(0), n.sum(0))
    out = dict(elo=float(est), se=float(se), games=int(n.sum()), clusters=M, n_boot=n_boot)
    if M < 2:
        out["se_boot"] = float("inf")
        return out
    rng = np.random.default_rng(seed)
    C = rng.multinomial(M, np.full(M, 1.0 / M), size=n_boot).astype(float)   # (B, M) cluster counts
    rb, _ = elo.fit_one(refs, C @ w, C @ n)
    out["se_boot"] = float(np.std(rb, ddof=1) * np.sqrt(M / (M - 1)))
    return out


def fit_rating(player: str, rows, ratings: dict, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict | None:
    """``player``'s rating with the ladder fixed from ``rows``: elo, se (analytic, binomial), se_boot (team-pair
    cluster bootstrap), se_used = max(se_boot, se) (what stopping and promotion use: the bootstrap, floored by the
    analytic SE so a player with no variation in its outcomes, e.g. all wins, cannot look certain), games, clusters.
    None without games."""
    cl = player_clusters(player, rows, ratings)
    if not cl:
        return None
    b = bootstrap(cl, ratings, n_boot, seed)
    b["se_used"] = max(b["se_boot"], b["se"])
    return b


def select_opponent(est: float, ratings: dict, counts: dict, band=(0.1, 0.9), batch: int = 10):
    """The next reference to play: among those whose expected score against ``est`` lies in ``band``, the one with the
    most information per game (p(1-p)), discounted by the games already played against it (1 + n / batch) so a rating
    spreads over the two or three nearest references instead of resting on one. With no reference in the band, the
    most informative (nearest) one. Returns (player, in_band)."""
    lo, hi = band
    best, best_in = None, False
    best_key = None
    for p, r in sorted(ratings.items()):
        e = elo.expected_score(est, r)
        inb = lo <= e <= hi
        key = (inb, e * (1 - e) / (1.0 + counts.get(p, 0) / max(batch, 1)) if inb else e * (1 - e))
        if best_key is None or key > best_key:
            best, best_in, best_key = p, inb, key
    return best, best_in


def promotion_check(player: str, est: float, se: float, per: dict, lad: "Ladder", band=PROMO_BAND, k: int = PROMO_K,
                    max_se: float = PROMO_MAX_SE, min_gap: float = PROMO_MIN_GAP,
                    offer_margin: float = OFFER_MARGIN) -> dict:
    """Whether a rated checkpoint would make a useful rung: its pooled score against the ``k`` references nearest its
    rating (among those it played) lies in ``band``, its SE is at most ``max_se`` and it is at least ``min_gap`` Elo from
    every reference. ``offer`` (rate suggests ``arena promote``) also needs the rating within ``offer_margin`` of the
    top rung or above it: rungs are wanted where the ladder runs out."""
    r = lad.ratings()
    played = [p for p in per if p in r and per[p]["games"]]
    near = lad.nearest(est, k, among=played)
    n = sum(per[p]["games"] for p in near)
    score = sum(per[p]["score"] * per[p]["games"] for p in near) / n if n else None
    gap = min(abs(est - x) for x in r.values())
    top_p, top_r = lad.top()
    out = dict(nearest=near, score_vs_nearest=score, games_vs_nearest=n, gap=gap, top=top_p, top_elo=top_r,
               band=list(band), max_se=max_se, min_gap=min_gap, reasons=[])
    if player in r:
        out["reasons"].append("already on the ladder")
    if score is None or not (band[0] <= score <= band[1]):
        out["reasons"].append(f"score vs nearest {score if score is None else round(score, 3)} outside {list(band)}")
    if not se <= max_se:
        out["reasons"].append(f"SE {se:.0f} > {max_se:.0f}")
    if gap < min_gap:
        out["reasons"].append(f"within {gap:.0f} Elo of a reference (min gap {min_gap:.0f})")
    out["eligible"] = not out["reasons"]
    out["offer"] = out["eligible"] and est >= top_r - offer_margin
    return out


def above_top(est: float, per: dict, lad: "Ladder", hi: float = 0.9) -> bool:
    """The rating is extrapolated: above the top rung (or scoring above ``hi`` against it)."""
    top_p, top_r = lad.top()
    return est > top_r or (top_p in per and per[top_p]["score"] > hi)


def play_ref(lad: "Ladder", play, ref: str, spec: str, player: str, n: int, rows, **kw) -> list[dict]:
    """``n`` games (rounded up to whole pairs) of ``spec`` against reference ``ref``: from the ladder's schedule, the
    next pairs ``player`` has not played against ``ref`` in ``rows`` (rows carry ``pairing`` and ``pair``); without a
    schedule, seeded random pairs (the old behaviour)."""
    sch = lad.schedule
    extra = dict(ladder=lad.version)
    if sch is None:
        return play(lad.spec(ref), spec, n + n % 2, extra=extra, **kw)
    k = (n + 1) // 2
    idx = sch.next_pairs(pairings.played_counts(player, ref, rows, sch.id), k)
    extra["pairing"] = sch.id
    return play(lad.spec(ref), spec, 2 * k, extra=extra, pairs=sch.rows(idx), **kw)


# ---- promotion
def promote(spec: str, ladder: str | None = None, store: str | None = None, games: int = 40, k_refs: int = 4,
            band=PROMO_BAND, k_check: int = PROMO_K, max_se: float = PROMO_MAX_SE, min_gap: float = PROMO_MIN_GAP,
            estimate: float | None = None, pool: str | None = None, port: int = server.DEFAULT_PORT, seed: int = 0,
            out: str = anchors.RESULTS, work: str | None = None, force: bool = False, dry_run: bool = False,
            verbose: bool = True, play=None) -> dict:
    """Freeze ``spec`` (run:<dir>@<u>) into the store, play its frozen copy against the ``k_refs`` references nearest
    its estimated rating (``games`` each, both seats, the fixed pool; games the frozen copy already played against a
    reference count towards them, so a rerun with other thresholds plays nothing new), fit it with every ladder rating held fixed and,
    if it passes ``promotion_check`` (or ``force``), add it to the ladder as a new rung.

    The estimate is ``estimate``, else the fit of the original spec's games in ``out``, else of the frozen copy's,
    else the ladder's median (a wrong start only costs information: the fit uses every game). ``play`` replaces
    anchors.play_match (tests)."""
    lad = Ladder.load(ladder, store)
    ver = lad.version
    pool = pool or lad.doc.get("pool", "md_v1")
    play = play or anchors.play_match
    prov = freeze(spec, lad.store)
    player = prov["player"]
    if player in lad.players:
        raise ValueError(f"{player} is already on the ladder ({lad.path})")
    r = lad.ratings()
    rows = results.load(out)
    if estimate is None:
        for who in (anchors.meta(spec)["player"], player):
            g = player_games(who, rows, r)
            if g:
                estimate = fit_against(who, g, r)["elo"]
                break
    if estimate is None:
        estimate = sorted(r.values())[len(r) // 2]
    # only references this machine can play (an anchor needs its venv; tests pass ``play`` and play everything)
    among = None if play is not anchors.play_match else [p for p in r if lad.playable(p)]
    if verbose and among is not None and len(among) < len(r):
        print(f"promote: skipping references without a venv: {sorted(set(r) - set(among))}", flush=True)
    refs = lad.nearest(estimate, k_refs, among=among)
    if verbose:
        print(f"promote {spec} -> {player} (ladder {ver}): estimate {estimate:.0f}, references {refs}", flush=True)
    if not dry_run:
        # only the shortfall: the frozen copy's earlier games against a reference count (a rerun resumes)
        have = per_opponent(player, player_games(player, rows, r))
        for ref in refs:
            n = games - have.get(ref, {}).get("games", 0)
            if n > 0:
                play_ref(lad, play, ref, prov["spec"], player, n, rows, pool=pool, port=port, seed=seed, out=out,
                         work=work, verbose=verbose)
    rows = results.load(out)
    g = player_games(player, rows, r)
    if not g:
        raise ValueError(f"no ok game of {player} against the ladder")
    fit = fit_rating(player, rows, r)
    per = per_opponent(player, g)
    check = promotion_check(player, fit["elo"], fit["se_used"], per, lad, band=band, k=k_check, max_se=max_se,
                            min_gap=min_gap)
    res = dict(player=player, spec=spec, frozen_spec=prov["spec"], elo=fit["elo"], se=fit["se"],
               se_boot=fit["se_boot"], se_used=fit["se_used"], games=fit["games"], clusters=fit["clusters"],
               vs=per, check=check, ladder_before=ver, promoted=False)
    if (check["eligible"] or force) and not dry_run:
        entry = {k: prov[k] for k in ("store_dir", "update", "run_id", "run_dir", "config_sha256", "params_sha256")}
        entry.update(elo=round(fit["elo"], 1), se=round(fit["se"], 1), se_boot=round(fit["se_boot"], 1),
                     games=fit["games"],
                     vs={p: dict(games=v["games"], score=round(v["score"], 3)) for p, v in per.items()},
                     added=results.now(), ladder_version=ver, results=os.path.relpath(os.path.abspath(out)),
                     forced=bool(force and not check["eligible"]))
        res["ladder_after"] = lad.add_rung(player, entry)
        lad.save()
        res["promoted"] = True
    return res


# ---- consistency
def consistency(lad: Ladder, rows, z_alarm: float = 2.0) -> dict:
    """Refit every game between ladder players freely (only the origin fixed) and compare with the fixed ratings:
    drift = free - fixed, z = drift / free SE; ``alarm`` when |z| > ``z_alarm`` for any player."""
    r = lad.ratings()
    games = results.bt_games(rows, set(r))
    f = elo.fit(games, lad.doc["origin"])
    out, alarm = {}, False
    for p in sorted(r, key=lambda q: -r[q]):
        if p not in f["ratings"] or f["games"].get(p, 0) == 0:
            out[p] = dict(fixed=r[p], free=None, se=None, drift=None, z=None, games=0)
            continue
        free, se = f["ratings"][p], f["se"][p]
        drift = free - r[p]
        z = drift / se if se > 0 else 0.0
        alarm |= abs(z) > z_alarm
        out[p] = dict(fixed=r[p], free=round(free, 1), se=round(se, 1), drift=round(drift, 1), z=round(z, 2),
                      games=f["games"][p])
    return dict(players=out, alarm=alarm, z_alarm=z_alarm, n_games=len(games), ladder=lad.version)


def show(lad: Ladder) -> str:
    lines = [f"ladder {lad.path} version {lad.version} (origin {lad.doc['origin']}, pool {lad.doc.get('pool')}, "
             f"store {lad.store})",
             f"pairings {lad.doc['pairings']['id'] if lad.doc.get('pairings') else 'none (random team pairs per match)'}"]
    for p, v in sorted(lad.players.items(), key=lambda kv: -kv[1]["elo"]):
        if v["kind"] == "anchor":
            prov = f"anchor {v['version']} ({v.get('source')})"
        else:
            prov = (f"run {v['run_id']} @ {v['update']} config {v['config_sha256'][:8]} params "
                    f"{v['params_sha256'][:8]}, added {v['added']} on {v['ladder_version']}")
        se = f"{v['se']:.1f}" + (f" (boot {v['se_boot']:.1f})" if v.get("se_boot") is not None else "")
        lines.append(f"{p:<40} {v['elo']:>7.1f} +- {se:<5} games {v['games']:<5} {prov}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arena ladder")
    ap.add_argument("action", nargs="?", default="show", choices=("show", "init", "pairings", "anchors"))
    ap.add_argument("--ladder", default=None)
    ap.add_argument("--store", default=None)
    ap.add_argument("--check", action="store_true", help="free refit of the ladder's games; alarm if drift > 2 SE")
    ap.add_argument("--results", nargs="+", default=None,
                    help="results files for --check (default arena/results.jsonl); anchors: the files to refit from")
    ap.add_argument("--write", action="store_true", help="anchors: replace the anchor block by the refit (rev + 1)")
    ap.add_argument("--z-alarm", type=float, default=2.0)
    ap.add_argument("--force", action="store_true", help="init: overwrite an existing ladder file")
    ap.add_argument("--ratings", default=calibrate.RATINGS,
                    help="init: anchor ratings file (e.g. a calibrate --paired fit)")
    ap.add_argument("--n", type=int, default=pairings.DEFAULT_N, help="pairings: team pairs in the schedule")
    ap.add_argument("--seed", type=int, default=0, help="pairings: schedule seed")
    a = ap.parse_args(argv)
    if a.action == "init":
        p = ladder_path(a.ladder)
        if os.path.exists(p) and not a.force:
            print(f"{p} exists (use --force to rebuild it from {a.ratings})", file=sys.stderr)
            return 1
        old = json.load(open(p)) if os.path.exists(p) else None
        lad = Ladder.from_anchor_ratings(a.ratings, store=a.store)
        pr = (old or {}).get("pairings")
        if pr:      # keep the schedule; a rebuilt ladder over an existing one is a new revision
            lad.doc["pairings"] = pr
        if old is not None:
            lad.doc["rev"] = int(old.get("rev", 0)) + 1
        lad.save(p)
        print(show(lad))
        return 0
    if a.action == "pairings":
        lad = Ladder.load(a.ladder, a.store)
        pool = lad.doc.get("pool", "md_v1")
        path = pairings.default_path(pool, a.n, a.seed)
        if os.path.exists(path):
            print(f"{path} exists: reusing it (schedules never change; pick another --seed or --n)")
        else:
            pairings.write(pairings.generate(pool, a.n, a.seed), path)
        ver = lad.attach_pairings(path)
        lad.save()
        print(f"ladder {lad.path}: pairings {lad.doc['pairings']['id']}, version {ver}")
        return 0
    if a.action == "anchors":
        return anchors_main(a)
    lad = Ladder.load(a.ladder, a.store)
    print(show(lad))
    if a.check:
        rows = [r for path in (a.results or [anchors.RESULTS]) for r in results.load(path)]
        c = consistency(lad, rows, a.z_alarm)
        print(f"\nconsistency: free refit of {c['n_games']} games between ladder players, origin "
              f"{lad.doc['origin']} fixed")
        for p, v in c["players"].items():
            flag = "  ALARM" if v["z"] is not None and abs(v["z"]) > a.z_alarm else ""
            print(f"{p:<40} fixed {v['fixed']:>7.1f}  free {v['free'] if v['free'] is not None else '-':>7}"
                  f" +- {v['se'] if v['se'] is not None else '-':<5}  drift {v['drift'] if v['drift'] is not None else '-':>6}"
                  f"  z {v['z'] if v['z'] is not None else '-':>5}  games {v['games']}{flag}")
        print("ALARM: a fixed rating drifted more than "
              f"{a.z_alarm} SE from the free refit" if c["alarm"] else "ok: every fixed rating within "
              f"{a.z_alarm} SE of the free refit")
        return 3 if c["alarm"] else 0
    return 0


def anchors_main(a) -> int:
    """``ladder anchors``: rebuild the anchor block from committed games (arena/anchor_fit.py). --check: exact match
    (exit 4 on a difference); --write: replace it (rev + 1) and print each anchor's shift."""
    from arena import anchor_fit
    lad = Ladder.load(a.ladder, a.store)
    files = [os.path.relpath(os.path.abspath(f), ARENA) for f in a.results] if a.results else None
    if a.write:
        if not files:
            print("--write needs --results", file=sys.stderr)
            return 2
        shift = anchor_fit.write(lad, files)
        lad.save()
        print(show(lad))
        for p, d in shift.items():
            print(f"shift {p:<40} {'new' if d is None else f'{d:+.1f}'}")
        print(f"ladder {lad.path}: version {lad.version}")
        return 0
    block, spec = anchor_fit.rebuild(lad, files)
    legacy = "anchor_fit" not in lad.doc
    diffs = anchor_fit.compare(lad.players, block, fields=("elo", "se", "games") if legacy else None)
    for p, v in block.items():
        print(f"{p:<40} {v['elo']:>7.1f} +- {v['se']:<5} (boot {v['se_boot']}) games {v['games']}")
    src = ", ".join(r["file"] for r in spec["results"])
    if diffs:
        print("MISMATCH between the ladder's anchor block and the refit of " + src + ":\n  " + "\n  ".join(diffs))
        return 4
    print(f"ok: the anchor block of {lad.version} is reproduced exactly by the refit of {src}"
          + (" (legacy ladder: elo, se, games compared)" if legacy else ""))
    return 0


def promote_main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arena promote")
    ap.add_argument("spec", help="run:<run_dir>[@<update>]")
    ap.add_argument("--ladder", default=None)
    ap.add_argument("--store", default=None)
    ap.add_argument("--games", type=int, default=40, help="games per reference (both seats)")
    ap.add_argument("--refs", type=int, default=4, help="references played: the nearest to the estimate")
    ap.add_argument("--band", type=float, nargs=2, default=list(PROMO_BAND),
                    help="pooled score vs the --k nearest references must lie in this band")
    ap.add_argument("--k", type=int, default=PROMO_K)
    ap.add_argument("--max-se", type=float, default=PROMO_MAX_SE)
    ap.add_argument("--min-gap", type=float, default=PROMO_MIN_GAP)
    ap.add_argument("--estimate", type=float, default=None, help="initial rating estimate (default: from --out)")
    ap.add_argument("--pool", default=None)
    ap.add_argument("--port", type=int, default=server.DEFAULT_PORT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=anchors.RESULTS)
    ap.add_argument("--work", default=None)
    ap.add_argument("--force", action="store_true", help="add the rung even if the check fails")
    ap.add_argument("--dry-run", action="store_true", help="no games, no ladder change: check from --out only")
    a = ap.parse_args(argv)
    res = promote(a.spec, a.ladder, a.store, a.games, a.refs, tuple(a.band), a.k, a.max_se, a.min_gap, a.estimate,
                  a.pool, a.port, a.seed, a.out, a.work, a.force, a.dry_run)
    c = res["check"]
    print(f"{res['player']}: Elo {res['elo']:.0f} +- {res['se']:.0f} over {res['games']} games (ladder "
          f"{res['ladder_before']}); score vs nearest {c['nearest']} "
          f"{c['score_vs_nearest'] if c['score_vs_nearest'] is None else round(c['score_vs_nearest'], 3)}")
    if res["promoted"]:
        print(f"promoted: new rung {res['player']} at {res['elo']:.1f}; ladder {res['ladder_after']}")
    else:
        print("not promoted: " + ("; ".join(c["reasons"]) or "dry run"))
    print(json.dumps(res, indent=1))
    return 0 if res["promoted"] or a.dry_run else 1


__all__ = ["Ladder", "freeze", "promote", "select_opponent", "promotion_check", "consistency"]
