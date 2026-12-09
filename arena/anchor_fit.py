"""The ladder's anchor block as a deterministic function of committed games (recomputable from scratch).

From ladder revision 3 on, the anchors' ratings are ONE joint Bradley-Terry fit over every committed
anchor-vs-anchor game listed in the ladder's ``anchor_fit`` block, with only the origin pinned (pikapro-random at
1000). Adding an anchor means playing it against the others on the ladder's schedule, appending its results file to
the list and refitting everything (existing anchors may shift; the shift is reported). Nothing depends on the order
in which anchors were added, and anyone can rebuild the block from the committed files:

    python -m arena ladder anchors --check                     # refit from the files the ladder lists; exact match
    python -m arena ladder anchors --results A.jsonl B.jsonl --write   # refit from these files, replace the block, rev + 1
    python -m arena ladder anchors --results A.jsonl --check   # check a ladder without an anchor_fit block (r2) on A

Procedure (``fit_block``), recorded in ``anchor_fit`` in ladder.json:

1. rows: every row of the listed files (sha256 checked) that is ``ok``, played on the ladder's schedule
   (``pairing`` = the ladder's schedule id) and between two registered anchors (arena/anchors.py ANCHORS, player id
   ``name@version``). Games are sorted before fitting, so file and row order do not matter.
2. ``elo.fit(games, origin)``: penalised BT MLE (prior sigma 1000 Elo), analytic SE from the inverse Hessian.
3. ``se_boot``: team-pair cluster bootstrap of the joint fit: clusters are (unordered anchor pair, pairing, pair
   index), i.e. every game of two anchors on one board (both seats, all rounds); N_BOOT resamples of the clusters with
   replacement (numpy default_rng(BOOT_SEED)), each refit with the same Newton solve; se_boot is the std of the
   resampled ratings times sqrt(M / (M - 1)).
4. entries: elo, se, se_boot rounded to 0.1, score (pooled) to 0.001, games; no timestamps, so the block is an exact
   function of the files. Rungs (promoted checkpoints) are not touched: they stay fitted with the ladder fixed.

Stdlib + numpy (no torch, no JAX).
"""
from __future__ import annotations

import os

import numpy as np

from arena import anchors, elo, results

ARENA = os.path.dirname(os.path.abspath(__file__))
N_BOOT = 200
BOOT_SEED = 0
PRIOR_SIGMA = 1000.0
METHOD = ("joint Bradley-Terry MLE over all listed anchor-vs-anchor games on the ladder schedule, origin pinned, "
          "prior sigma 1000 Elo; se analytic (inverse penalised Hessian); se_boot team-pair cluster bootstrap "
          "(clusters: unordered anchor pair x pair index), 200 resamples, seed 0 (arena/anchor_fit.py)")
FIELDS = ("kind", "anchor", "version", "elo", "se", "se_boot", "games", "score", "source")


def anchor_players() -> dict:
    """{player id: anchor name} of every registered anchor."""
    return {anchors.meta(n)["player"]: n for n in anchors.ANCHORS}


def sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_rows(rows, pairing: str | None, players) -> list[dict]:
    """ok rows on schedule ``pairing`` (None: any) between two of ``players``."""
    out = []
    for r in rows:
        if not r.get("ok") or (pairing is not None and r.get("pairing") != pairing):
            continue
        if r["p1"]["player"] in players and r["p2"]["player"] in players:
            out.append(r)
    return out


def _clusters(rows):
    """{(sorted pair of players, pairing, pair index): [(p1, p2, score of p1), ...]} with sorted keys."""
    cl: dict = {}
    for i, r in enumerate(rows):
        a, b = r["p1"]["player"], r["p2"]["player"]
        s = 0.5 if r.get("tie") else (1.0 if r["winner"] == "p1" else 0.0)
        key = (tuple(sorted((a, b))), r.get("pairing"), r["pair"] if r.get("pair") is not None else f"row{i}")
        cl.setdefault(key, []).append((a, b, s))
    return {k: cl[k] for k in sorted(cl, key=repr)}


def _fit_weighted(players, W, N, fixed: dict, prior_sigma: float = PRIOR_SIGMA, iters: int = 500, tol: float = 1e-9):
    """elo.fit's Newton solve on tallies W, N of shape (B, n, n) (B independent problems). Returns (B, n) Elo."""
    is_fixed = np.array([p in fixed for p in players])
    free = np.where(~is_fixed)[0]
    centre = float(np.mean([fixed[p] for p in fixed])) / elo.SCALE
    r0 = np.array([fixed[p] / elo.SCALE if p in fixed else centre for p in players])
    r = np.tile(r0, (W.shape[0], 1))
    prior = (elo.SCALE / prior_sigma) ** 2
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(r[:, :, None] - r[:, None, :])))
        grad = (W - N * p).sum(2) - prior * (r - centre)
        npq = N * p * (1 - p)
        H = -npq
        idx = np.arange(len(players))
        H[:, idx, idx] = npq.sum(2) + prior
        Hf = H[:, free][:, :, free]
        step = np.linalg.solve(Hf, grad[:, free][..., None])[..., 0]
        r[:, free] += np.clip(step, -1.0, 1.0)
        if np.max(np.abs(step)) < tol:
            break
    return r * elo.SCALE


def fit_block(rows, origin: dict, pairing: str | None, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """The anchor entries {player: {...}} from ``rows`` (step 1 of the procedure is applied here)."""
    names = anchor_players()
    sel = select_rows(rows, pairing, names)
    games = sorted(results.bt_games(sel))
    f = elo.fit(games, origin, prior_sigma=PRIOR_SIGMA)
    players = sorted(f["ratings"])
    pi = {p: i for i, p in enumerate(players)}
    cl = _clusters(sel)
    M = len(cl)
    Wc = np.zeros((M, len(players), len(players)))
    Nc = np.zeros_like(Wc)
    for m, gs in enumerate(cl.values()):
        for a, b, s in gs:
            i, j = pi[a], pi[b]
            Wc[m, i, j] += s
            Wc[m, j, i] += 1 - s
            Nc[m, i, j] += 1
            Nc[m, j, i] += 1
    se_boot = {p: 0.0 for p in players}
    if M >= 2 and n_boot:
        C = np.random.default_rng(seed).multinomial(M, np.full(M, 1.0 / M), size=n_boot).astype(float)
        rb = _fit_weighted(players, np.einsum("bm,mij->bij", C, Wc), np.einsum("bm,mij->bij", C, Nc), origin)
        sd = np.std(rb, axis=0, ddof=1) * np.sqrt(M / (M - 1))
        se_boot = {p: float(sd[pi[p]]) for p in players}
    score: dict = {}
    for a, b, s in games:
        score[a] = score.get(a, 0.0) + s
        score[b] = score.get(b, 0.0) + 1.0 - s
    out = {}
    for p in sorted(players, key=lambda q: (-round(f["ratings"][q], 1), q)):
        if p not in names:
            continue
        n = f["games"][p]
        m = anchors.meta(names[p])
        out[p] = dict(kind="anchor", anchor=names[p], version=m["version"], elo=round(f["ratings"][p], 1),
                      se=round(f["se"][p], 1), se_boot=0.0 if p in origin else round(se_boot[p], 1), games=n,
                      score=round(score.get(p, 0.0) / n, 3) if n else None, source="anchor_fit")
    return out


def load_rows(files) -> tuple[list[dict], list[dict]]:
    """Rows of the listed results files (paths relative to arena/ or absolute) and their [{file, sha256}] record."""
    rows, rec = [], []
    for fp in files:
        path = fp if os.path.isabs(fp) else os.path.join(ARENA, fp)
        rows += results.load(path)
        rel = os.path.relpath(os.path.abspath(path), ARENA)
        rec.append(dict(file=rel, sha256=sha256_file(path)))
    return rows, rec


def spec_for(lad, files) -> dict:
    """The ``anchor_fit`` block for ``files`` on ladder ``lad``."""
    _, rec = load_rows(files)
    sch = lad.doc.get("pairings") or {}
    return dict(results=rec, pairing=sch.get("id"), origin=lad.doc["origin"], method=METHOD, n_boot=N_BOOT,
                boot_seed=BOOT_SEED, prior_sigma=PRIOR_SIGMA)


def rebuild(lad, files=None) -> tuple[dict, dict]:
    """(anchor entries, anchor_fit spec) refitted from ``files`` (default: the ladder's own anchor_fit list)."""
    spec = lad.doc.get("anchor_fit")
    if files is None:
        if not spec:
            raise ValueError("the ladder has no anchor_fit block: give --results (e.g. the r2 calibration file)")
        for r in spec["results"]:
            path = os.path.join(ARENA, r["file"])
            if sha256_file(path) != r["sha256"]:
                raise ValueError(f"{r['file']}: sha256 differs from the ladder's anchor_fit record")
        files = [r["file"] for r in spec["results"]]
        n_boot, seed, pairing = spec["n_boot"], spec["boot_seed"], spec["pairing"]
    else:
        spec = spec_for(lad, files)
        n_boot, seed, pairing = N_BOOT, BOOT_SEED, spec["pairing"]
    rows, _ = load_rows(files)
    return fit_block(rows, lad.doc["origin"], pairing, n_boot=n_boot, seed=seed), spec


def compare(committed: dict, rebuilt: dict, fields=None) -> list[str]:
    """Differences between the ladder's anchor entries and a rebuild (``fields``: only these keys, e.g. for a legacy
    ladder whose entries carry timestamps and no se_boot)."""
    diffs = []
    want = {p: v for p, v in committed.items() if v.get("kind") == "anchor"}
    for p in sorted(set(want) | set(rebuilt)):
        if p not in want or p not in rebuilt:
            diffs.append(f"{p}: {'missing from the rebuild' if p in want else 'not in the ladder'}")
            continue
        keys = fields or sorted(set(want[p]) | set(rebuilt[p]))
        for k in keys:
            if want[p].get(k) != rebuilt[p].get(k):
                diffs.append(f"{p}.{k}: ladder {want[p].get(k)!r} rebuild {rebuilt[p].get(k)!r}")
    return diffs


def write(lad, files) -> dict:
    """Replace the ladder's anchor entries by the joint refit of ``files`` (rev + 1). Returns {player: shift}."""
    block, spec = rebuild(lad, files)
    old = {p: v["elo"] for p, v in lad.players.items() if v.get("kind") == "anchor"}
    rungs = {p: v for p, v in lad.players.items() if v.get("kind") != "anchor"}
    lad.doc["players"] = dict(block, **rungs)
    lad.doc["anchor_fit"] = spec
    lad.doc["rev"] = int(lad.doc.get("rev", 0)) + 1
    return {p: (round(block[p]["elo"] - old[p], 1) if p in old else None) for p in block}
