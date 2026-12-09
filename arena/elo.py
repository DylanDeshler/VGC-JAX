"""Bradley-Terry ratings with some players held fixed (arena copy of train/elo.py's fit; no coupling to train/).

Model: P(i beats j) = 1 / (1 + 10^((R_j - R_i) / 400)); draws count half a win to each side. The free players' ratings
are the penalised maximum-likelihood fit (Newton steps, as in train/elo.py) with a weak Gaussian prior (sigma
``prior_sigma`` Elo, centred on the mean of the fixed ratings) so a player that only won or only lost stays finite.
Fixed players never move: ``fit(games, {"pikapro-random@0.3.0": 1000})`` calibrates the anchors around one fixed bot,
and ``fit_with_fixed(games, anchors)`` rates new players (our checkpoints) with every anchor held at its calibrated
rating, so ratings from different runs share one scale.

Standard errors: from the inverse of the full penalised Hessian over the free players (fixed players have SE 0;
the anchors' own uncertainty is not propagated into ``fit_with_fixed``).
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import numpy as np

SCALE = 400.0 / math.log(10.0)  # Elo per natural-log unit of strength


def tally(games: Iterable[tuple[str, str, float]]):
    """``games``: (a, b, score of a in [0, 1]) per game. Returns (players, W, N): W[i, j] the score of i vs j."""
    games = list(games)
    players = sorted({g[0] for g in games} | {g[1] for g in games})
    idx = {p: i for i, p in enumerate(players)}
    n = len(players)
    W, N = np.zeros((n, n)), np.zeros((n, n))
    for a, b, s in games:
        i, j = idx[a], idx[b]
        W[i, j] += s
        W[j, i] += 1.0 - s
        N[i, j] += 1.0
        N[j, i] += 1.0
    return players, W, N


def fit(games: Iterable[tuple[str, str, float]], fixed: Mapping[str, float], prior_sigma: float = 1000.0,
        iters: int = 500, tol: float = 1e-9):
    """Ratings and SEs (Elo) of every player in ``games``, with the players in ``fixed`` held at their ratings.

    Returns {"ratings": {p: elo}, "se": {p: elo}, "games": {p: n}, "fixed": [...]}. Fixed players that played no game
    are reported as given (SE 0, 0 games). At least one fixed player is required (else the scale has no origin)."""
    if not fixed:
        raise ValueError("fit needs at least one fixed player")
    players, W, N = tally(games)
    for p in fixed:
        if p not in players:
            players.append(p)
    n = len(players)
    if W.shape[0] < n:
        W2, N2 = np.zeros((n, n)), np.zeros((n, n))
        m = W.shape[0]
        W2[:m, :m], N2[:m, :m] = W, N
        W, N = W2, N2
    is_fixed = np.array([p in fixed for p in players])
    free = np.where(~is_fixed)[0]
    centre = float(np.mean([fixed[p] for p in fixed])) / SCALE
    r = np.array([fixed[p] / SCALE if p in fixed else centre for p in players])
    prior = (SCALE / prior_sigma) ** 2  # 1 / sigma^2 in log units
    for _ in range(iters):
        if not len(free):
            break
        p = 1.0 / (1.0 + np.exp(-(r[:, None] - r[None, :])))
        grad = (W - N * p).sum(1) - prior * (r - centre)
        H = -(N * p * (1 - p))  # Hessian of the negative penalised log-likelihood
        np.fill_diagonal(H, (N * p * (1 - p)).sum(1) + prior)
        Hf = H[np.ix_(free, free)]
        step = np.linalg.solve(Hf, grad[free])
        r[free] += np.clip(step, -1.0, 1.0)
        if np.max(np.abs(step)) < tol:
            break
    se = np.zeros(n)
    if len(free):
        p = 1.0 / (1.0 + np.exp(-(r[:, None] - r[None, :])))
        H = -(N * p * (1 - p))
        np.fill_diagonal(H, (N * p * (1 - p)).sum(1) + prior)
        cov = np.linalg.inv(H[np.ix_(free, free)])
        se[free] = np.sqrt(np.diag(cov)) * SCALE
    return {
        "ratings": {q: float(r[i] * SCALE) for i, q in enumerate(players)},
        "se": {q: float(se[i]) for i, q in enumerate(players)},
        "games": {q: int(N[i].sum()) for i, q in enumerate(players)},
        "fixed": sorted(fixed),
    }


def fit_with_fixed(games: Iterable[tuple[str, str, float]], anchors: Mapping[str, float], **kw):
    """Rate the non-anchor players of ``games`` with every anchor held at its rating (``anchors``: name -> Elo, e.g.
    ``load_anchor_ratings()``). Games between two anchors carry no information here and are ignored."""
    games = [g for g in games if not (g[0] in anchors and g[1] in anchors)]
    used = {g[0] for g in games} | {g[1] for g in games}
    unknown_only = [g for g in games if g[0] not in anchors and g[1] not in anchors]
    if games and len(unknown_only) == len(games):
        raise ValueError("no game against an anchor: nothing ties these players to the anchor scale")
    fixed = {a: r for a, r in anchors.items() if a in used} or dict(anchors)
    return fit(games, fixed, **kw)


def fit_one(refs, W, N, prior_sigma: float = 1000.0, iters: int = 100, tol: float = 1e-9):
    """One free player against fixed references, vectorised over resamples: the same penalised fit as
    ``fit_with_fixed`` gives that player (prior centred on the mean rating of the references it played).

    ``refs``: (O,) Elo of the references; ``W``, ``N``: (..., O) the player's score and games against each (leading
    axes are independent problems, e.g. bootstrap resamples). Returns (elo, analytic se), each of shape (...)."""
    refs = np.asarray(refs, float) / SCALE
    W, N = np.asarray(W, float), np.asarray(N, float)
    used = N.reshape(-1, N.shape[-1]).sum(0) > 0
    centre = float(refs[used].mean() if used.any() else refs.mean())
    prior = (SCALE / prior_sigma) ** 2
    r = np.full(W.shape[:-1], centre)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(r[..., None] - refs)))
        grad = (W - N * p).sum(-1) - prior * (r - centre)
        h = (N * p * (1 - p)).sum(-1) + prior
        step = np.clip(grad / h, -1.0, 1.0)
        r = r + step
        if np.max(np.abs(step)) < tol:
            break
    p = 1.0 / (1.0 + np.exp(-(r[..., None] - refs)))
    h = (N * p * (1 - p)).sum(-1) + prior
    return r * SCALE, np.sqrt(1.0 / h) * SCALE


def expected_score(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
