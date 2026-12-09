"""Elo ratings for training runs.

Players: the random-legal bot ('random', anchored at Elo 0), the highest-base-power heuristic bot ('heuristic') and the
policy's rated snapshots ('u<update>': the parameters at that update, saved to {out_dir}/elo/params_<update>.msgpack).
Every evaluation plays the current snapshot against both bots and a spread of earlier snapshots (the most recent few
plus log-spaced older ones) and appends the results to {out_dir}/elo/games.jsonl. Ratings are the Bradley-Terry
maximum-likelihood fit of every recorded game (draws count half a win to each side), refit from scratch after each
evaluation, in Elo units (400 log10 odds), with a weak Gaussian prior (sigma 1000 Elo) so a player that has only won or
only lost stays finite. The curve of snapshot rating vs update is written to elo.csv and elo.png.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

ANCHOR = "random"
SCALE = 400.0 / math.log(10.0)


class EloBook:
    def __init__(self, out_dir):
        self.dir = os.path.join(out_dir, "elo")
        os.makedirs(self.dir, exist_ok=True)
        self.games_path = os.path.join(self.dir, "games.jsonl")
        self.games = []
        if os.path.exists(self.games_path):
            self.games = [json.loads(line) for line in open(self.games_path) if line.strip()]

    # ---- bookkeeping
    def snapshot_path(self, update):
        return os.path.join(self.dir, f"params_{update}.msgpack")

    def snapshots(self):
        """Updates of the saved rated snapshots, ascending."""
        out = []
        for f in os.listdir(self.dir):
            if f.startswith("params_") and f.endswith(".msgpack"):
                out.append(int(f[len("params_"):-len(".msgpack")]))
        return sorted(out)

    def opponents(self, update, n_recent=4, n_old=4):
        """Earlier snapshots to play at this update: the n_recent latest plus n_old log-spaced older ones."""
        prev = [u for u in self.snapshots() if u < update]
        recent = prev[-n_recent:]
        older = prev[:-n_recent] if len(prev) > n_recent else []
        pick = []
        if older:
            idx = np.unique(np.round(np.geomspace(1, len(older), num=min(n_old, len(older)))).astype(int) - 1)
            pick = [older[i] for i in idx]
        return sorted(set(pick + recent))

    def record(self, a, b, wins, draws, games):
        g = dict(a=a, b=b, wins=float(wins), draws=float(draws), games=float(games))
        self.games.append(g)
        with open(self.games_path, "a") as f:
            f.write(json.dumps(g) + "\n")

    # ---- fit
    def fit(self, iters=500):
        players = sorted({g["a"] for g in self.games} | {g["b"] for g in self.games} | {ANCHOR})
        idx = {p: i for i, p in enumerate(players)}
        n = len(players)
        W = np.zeros((n, n))          # W[i, j]: score of i vs j (wins + draws / 2)
        Ng = np.zeros((n, n))
        for g in self.games:
            i, j = idx[g["a"]], idx[g["b"]]
            s = g["wins"] + 0.5 * g["draws"]
            W[i, j] += s
            W[j, i] += g["games"] - s
            Ng[i, j] += g["games"]
            Ng[j, i] += g["games"]
        r = np.zeros(n)               # natural-log strengths
        prior = (SCALE / 1000.0) ** 2  # 1 / sigma^2 in log units
        for _ in range(iters):        # Newton steps on the penalised log-likelihood
            p = 1.0 / (1.0 + np.exp(-(r[:, None] - r[None, :])))
            grad = (W - Ng * p).sum(1) - prior * r
            hdiag = (Ng * p * (1 - p)).sum(1) + prior
            step = grad / hdiag
            r = r + np.clip(step, -1.0, 1.0)
            r -= r[idx[ANCHOR]]
            if np.max(np.abs(step)) < 1e-6:
                break
        # standard errors (Elo): the inverse of the penalised Hessian's diagonal (marginal, ignoring covariance; the
        # anchor is fixed at 0)
        p = 1.0 / (1.0 + np.exp(-(r[:, None] - r[None, :])))
        hdiag = (Ng * p * (1 - p)).sum(1) + prior
        self.se = {q: (0.0 if q == ANCHOR else float(SCALE / math.sqrt(hdiag[idx[q]]))) for q in players}
        return {p: float(r[idx[p]] * SCALE) for p in players}

    def curve(self, ratings):
        """[(update, elo)] of the rated snapshots, ascending."""
        return sorted((int(p[1:]), e) for p, e in ratings.items() if p.startswith("u"))

    def write(self, ratings):
        cur = self.curve(ratings)
        with open(os.path.join(self.dir, "..", "elo.csv"), "w") as f:
            f.write("update,elo\n")
            for u, e in cur:
                f.write(f"{u},{e:.1f}\n")
        with open(os.path.join(self.dir, "ratings.json"), "w") as f:
            json.dump(ratings, f, indent=1)
        if getattr(self, "se", None):
            with open(os.path.join(self.dir, "ratings_se.json"), "w") as f:
                json.dump(self.se, f, indent=1)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return
        fig, ax = plt.subplots(figsize=(7, 4))
        if cur:
            ax.plot([u for u, _ in cur], [e for _, e in cur], marker="o", ms=3, lw=1.5, color="#2b6cb0",
                    label="policy snapshot")
        for name, style in (("random", ":"), ("heuristic", "--")):
            if name in ratings:
                ax.axhline(ratings[name], ls=style, lw=1, color="#555555", label=f"{name} bot")
        ax.set_xlabel("update")
        ax.set_ylabel("Elo (random bot = 0)")
        ax.set_title("Elo vs training update")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(self.dir, "..", "elo.png"), dpi=120)
        plt.close(fig)
