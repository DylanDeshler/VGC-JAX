"""Readers for the files a train/pilot_ppo.py run directory holds (stdlib only: no JAX, no numpy).

The trainer writes (see train/pilot_ppo.py):
  train_log.jsonl          metric lines (every --log_interval updates: 'pg_loss', 'approx_kl', ..., 'sec_per_update',
                           'battles_per_sec', 'gpu/*', 'host/*') and eval lines (every --eval_every: 'eval/<opp>/<k>',
                           'eval/elo', 'eval_seconds'); every line carries 'update', 'ts', 'session', 'wall_hours'
  heartbeat.json           {update, ts, phase: compiling / train / eval / ckpt / done, session}
  sessions.jsonl           one line per process start (argv, config, resumed_from_update, devices, git)
  config.json              the latest session's flags (overwritten on resume)
  diagnostics/diag_<u>.json, elo/games.jsonl, elo/ratings.json, elo/ratings_se.json, elo.csv

Sessions: a resumed run appends to the same train_log.jsonl. A line starts a new segment when its 'session' differs
from the previous line's or its 'update' goes backwards (logs written before the 'session' field existed). When
segments overlap (a crash after the last checkpoint replays updates), the later segment wins: a line of segment s is
kept only if its update is below the first update of every later segment (`Segment.cutoff`).

Elo: every evaluation refits all ratings, so the 'eval/elo' values in train_log go stale; charts use the latest fit
(elo/ratings.json + ratings_se.json) via `load_elo`.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

LOG = "train_log.jsonl"


# ---------------------------------------------------------------------------------------------------- JSONL tailing
def read_jsonl_from(path, offset=0):
    """Complete lines of `path` from byte `offset`: ([(start_byte, record)], next_offset, reset).

    A trailing line without its newline (being written) is left for the next call. If the file shrank below `offset`
    (rewritten / truncated) reading restarts at 0 and reset is True. Unparseable lines are skipped."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return [], 0, offset != 0
    reset = size < offset
    if reset:
        offset = 0
    out = []
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(size - offset)
    pos = 0
    while True:
        nl = data.find(b"\n", pos)
        if nl < 0:
            break
        line = data[pos:nl].strip()
        if line:
            try:
                rec = json.loads(line)   # Python's json accepts NaN / Infinity, as the trainer writes them
            except ValueError:
                rec = None
            if isinstance(rec, dict):
                out.append((offset + pos, rec))
        pos = nl + 1
    return out, offset + pos, reset


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_jsonl(path):
    recs, _, _ = read_jsonl_from(path, 0)
    return [r for _, r in recs]


# ---------------------------------------------------------------------------------------------------- line kinds
def is_eval(rec):
    return any(k.startswith("eval/") for k in rec)


def is_metric(rec):
    return "pg_loss" in rec


# ---------------------------------------------------------------------------------------------------- sessions
@dataclass
class Segment:
    index: int
    session: str | None
    first_update: int
    last_update: int
    first_ts: float | None
    last_ts: float | None
    n_lines: int = 0
    cutoff: float = math.inf    # lines of this segment with update >= cutoff are superseded by a later segment

    def to_json(self):
        return dict(index=self.index, session=self.session, first_update=self.first_update,
                    last_update=self.last_update, first_ts=self.first_ts, last_ts=self.last_ts, n_lines=self.n_lines,
                    cutoff=None if math.isinf(self.cutoff) else self.cutoff)


class Segmenter:
    """Incremental session segmentation: feed records in file order, each gets a segment index."""

    def __init__(self):
        self.segments: list[Segment] = []
        self._last_update = None
        self._last_session = None

    def add(self, rec):
        u = rec.get("update")
        u = int(u) if isinstance(u, (int, float)) and math.isfinite(u) else None
        s = rec.get("session")
        ts = rec.get("ts")
        new = (not self.segments
               or (s is not None and self._last_session is not None and s != self._last_session)
               or (u is not None and self._last_update is not None and u < self._last_update))
        if new:
            self.segments.append(Segment(len(self.segments), s, u if u is not None else 0, u if u is not None else 0,
                                         ts, ts))
            self._update_cutoffs()
        seg = self.segments[-1]
        seg.n_lines += 1
        if u is not None:
            seg.last_update = max(seg.last_update, u)
            self._last_update = u
        if ts is not None:
            seg.last_ts = ts
            seg.first_ts = seg.first_ts if seg.first_ts is not None else ts
        if s is not None:
            self._last_session = s
            seg.session = seg.session or s
        return seg.index

    def _update_cutoffs(self):
        low = math.inf
        for seg in reversed(self.segments):
            seg.cutoff = low
            low = min(low, seg.first_update)


def segment(records):
    """Segment a list of records: (segment index per record, [Segment])."""
    sg = Segmenter()
    idx = [sg.add(r) for r in records]
    return idx, sg.segments


def dedupe(records, seg_idx, segments):
    """The records that survive resume overlap (later segment wins), in file order."""
    return [r for r, s in zip(records, seg_idx) if not (r.get("update", -1) >= segments[s].cutoff)]


# ---------------------------------------------------------------------------------------------------- derived series
def ema(values, smoothing=0.9):
    """Debiased exponential moving average (TensorBoard-style); None / non-finite values are skipped (carry the last)."""
    out, acc, w = [], 0.0, 0.0
    for v in values:
        if isinstance(v, (int, float)) and math.isfinite(v):
            acc = smoothing * acc + (1 - smoothing) * v
            w = smoothing * w + (1 - smoothing)
        out.append(acc / w if w > 0 else None)
    return out


def series(records, key):
    """[(update, value)] of the records that have `key` (non-numeric values dropped)."""
    return [(r.get("update"), r[key]) for r in records if isinstance(r.get(key), (int, float))
            and not isinstance(r.get(key), bool)]


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def median(xs):
    xs = sorted(x for x in xs if finite(x))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def sanitize(obj):
    """JSON for browsers: NaN / Infinity -> None (the server's alerts see the raw values)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------------------------------- run log cache
class RunLog:
    """train_log.jsonl of one run, tailed incrementally: records with their byte offsets and segment indices."""

    def __init__(self, run_dir):
        self.path = os.path.join(run_dir, LOG)
        self.offsets: list[int] = []
        self.records: list[dict] = []
        self.seg_idx: list[int] = []
        self.seg = Segmenter()
        self.next_offset = 0

    def refresh(self):
        recs, nxt, reset = read_jsonl_from(self.path, self.next_offset)
        if reset:
            self.__init__(os.path.dirname(self.path))
            recs, nxt, _ = read_jsonl_from(self.path, 0)
        for off, r in recs:
            self.offsets.append(off)
            self.records.append(r)
            self.seg_idx.append(self.seg.add(r))
        self.next_offset = nxt
        return reset

    @property
    def segments(self):
        return self.seg.segments

    def since(self, offset):
        """(records with start byte >= offset annotated with '_seg', reset flag) -- a client tail."""
        reset = offset > self.next_offset
        if reset:
            offset = 0
        # offsets ascend: binary search
        lo, hi = 0, len(self.offsets)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.offsets[mid] < offset:
                lo = mid + 1
            else:
                hi = mid
        out = [dict(r, _seg=s) for r, s in zip(self.records[lo:], self.seg_idx[lo:])]
        return out, reset

    def kept(self):
        return dedupe(self.records, self.seg_idx, self.segments)

    def split(self):
        """(metric lines, eval lines) after dedupe."""
        k = self.kept()
        return [r for r in k if is_metric(r)], [r for r in k if is_eval(r)]


# ---------------------------------------------------------------------------------------------------- Elo
def load_elo(run_dir):
    """The latest Bradley-Terry fit: ratings, standard errors, the snapshot curve and game aggregates."""
    d = os.path.join(run_dir, "elo")
    ratings = read_json(os.path.join(d, "ratings.json"), {}) or {}
    se = read_json(os.path.join(d, "ratings_se.json"), {}) or {}
    curve = []
    for p, e in ratings.items():
        if p.startswith("u") and p[1:].isdigit():
            curve.append(dict(update=int(p[1:]), elo=e, se=se.get(p)))
    curve.sort(key=lambda c: c["update"])
    games = read_jsonl(os.path.join(d, "games.jsonl"))
    per_player, pairs = {}, {}
    total = 0.0
    for g in games:
        a, b, n = g.get("a"), g.get("b"), float(g.get("games", 0))
        w, dr = float(g.get("wins", 0)), float(g.get("draws", 0))
        total += n
        for p in (a, b):
            per_player[p] = per_player.get(p, 0.0) + n
        key = f"{a}|{b}"
        acc = pairs.setdefault(key, dict(a=a, b=b, games=0.0, wins=0.0, draws=0.0))
        acc["games"] += n
        acc["wins"] += w
        acc["draws"] += dr
    bots = {k: dict(elo=ratings[k], se=se.get(k)) for k in ("random", "heuristic") if k in ratings}
    return dict(ratings=ratings, se=se, curve=curve, bots=bots, h2h=h2h_matrix(games, ratings),
                games=dict(n_records=len(games), total_games=total, per_player=per_player,
                           pairs=sorted(pairs.values(), key=lambda x: (x["a"], x["b"]))))


# ---------------------------------------------------------------------------------------------------- evaluation stats
def wilson(k, n, z=1.96):
    """Wilson score interval (lo, hi) of a binomial proportion k / n (draws counted as half wins are fine: k may be
    fractional); (None, None) when n <= 0."""
    if not finite(n) or n <= 0:
        return None, None
    p = min(max(k / n, 0.0), 1.0)
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def eval_table(evals):
    """Eval lines -> one row per (update, opponent): n (battles that finished; older runs without eval/<opp>/n get
    None), win / draw / score / finished / turns, and Wilson 95% CIs of win and score (None without n)."""
    out = []
    for r in evals:
        opp = {}
        for k, v in r.items():
            parts = k.split("/")
            if len(parts) == 3 and parts[0] == "eval":
                opp.setdefault(parts[1], {})[parts[2]] = v
        for name, d in opp.items():
            n = d.get("n") if finite(d.get("n")) else None
            row = dict(update=r.get("update"), opp=name, n=n, **{k: d.get(k) for k in
                                                                   ("win", "draw", "score", "finished", "turns")})
            for k in ("win", "score"):
                lo, hi = wilson(d[k] * n, n) if n and finite(d.get(k)) else (None, None)
                row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
            out.append(row)
    return out


def elo_expected(ra, rb):
    """Bradley-Terry expected score of a against b (Elo units: 400 log10 odds)."""
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def head_to_head(games):
    """Aggregate elo/games.jsonl records into ordered pair cells: {(a, b): dict(games, wins, draws, score)} with both
    orientations (b vs a = the complement), score = (wins + draws / 2) / games from the row player's side."""
    acc = {}
    for g in games:
        a, b, n = g.get("a"), g.get("b"), float(g.get("games", 0) or 0)
        if a is None or b is None or n <= 0:
            continue
        w, dr = float(g.get("wins", 0) or 0), float(g.get("draws", 0) or 0)
        for (x, y, wx) in ((a, b, w), (b, a, n - w - dr)):
            c = acc.setdefault((x, y), dict(games=0.0, wins=0.0, draws=0.0))
            c["games"] += n
            c["wins"] += wx
            c["draws"] += dr
    for c in acc.values():
        c["score"] = (c["wins"] + 0.5 * c["draws"]) / c["games"]
    return acc


def _player_key(p):
    """Bots first (random, heuristic), then snapshots by update, then anything else by name."""
    if p == "random":
        return (0, 0, p)
    if p == "heuristic":
        return (0, 1, p)
    if p.startswith("u") and p[1:].isdigit():
        return (1, int(p[1:]), p)
    return (2, 0, p)


def h2h_matrix(games, ratings=None):
    """Snapshot head-to-head heatmap + expected-vs-observed points from games.jsonl.
    players: ordered (bots, snapshots by update, others); cells: [i, j, score, games] for every played ordered pair;
    points: one per unordered played pair (a = the later / row player): observed score, expected from `ratings`
    (latest fit), games, Wilson 95% CI."""
    acc = head_to_head(games)
    players = sorted({p for k in acc for p in k}, key=_player_key)
    idx = {p: i for i, p in enumerate(players)}
    cells = [[idx[a], idx[b], c["score"], c["games"]] for (a, b), c in acc.items()]
    points = []
    for (a, b), c in acc.items():
        if _player_key(a) <= _player_key(b):   # one orientation: the later player as the row
            continue
        lo, hi = wilson(c["wins"] + 0.5 * c["draws"], c["games"])
        ra, rb = (ratings or {}).get(a), (ratings or {}).get(b)
        points.append(dict(a=a, b=b, games=c["games"], observed=c["score"], lo=lo, hi=hi,
                           expected=elo_expected(ra, rb) if finite(ra) and finite(rb) else None))
    points.sort(key=lambda d: (_player_key(d["a"]), _player_key(d["b"])))
    return dict(players=players, cells=cells, points=points)


def pfsp_probs(hof_wins, hof_games, hof_update, sampling="pfsp", power=1.0):
    """P(slot | a snapshot is drawn), exactly as train/ppo.py pfsp_probs (stdlib: older diags lack league.pfsp_p)."""
    lg = []
    for w, g, u in zip(hof_wins, hof_games, hof_update):
        if u is None or u < 0:
            lg.append(-math.inf)
        elif sampling == "pfsp":
            wr = (w + 1.0) / (g + 2.0)
            lg.append(power * math.log(min(max(1.0 - wr, 1e-3), 1.0)))
        else:
            lg.append(0.0)
    if not lg or all(math.isinf(x) for x in lg):
        return [0.0] * len(lg)
    m = max(lg)
    e = [math.exp(x - m) if not math.isinf(x) else 0.0 for x in lg]
    s = sum(e)
    return [x / s for x in e]


def entropy(p):
    """Shannon entropy (nats) of a probability vector (zeros skipped)."""
    return -sum(x * math.log(x) for x in p if x > 0)


USAGE_TOP = 40


def summarize_diag(d, config=None):
    """The compact per-evaluation record the Evaluation / League / Behaviour pages chart over time: update, the Elo
    fit at that evaluation, eval results, league table (+ PFSP weights: logged league.pfsp_p, else derived from the
    EMA counts and the run's config, flagged pfsp_derived), PFSP entropy / #filled, and the top USAGE_TOP species."""
    cfg = config or {}
    lg = dict(d.get("league") or {})
    if lg.get("hof_update") is not None:
        hu = lg["hof_update"]
        if lg.get("pfsp_p") is None and lg.get("hof_wins") is not None:
            lg["pfsp_p"] = pfsp_probs(lg["hof_wins"], lg.get("hof_games") or [0.0] * len(hu), hu,
                                      lg.get("sampling") or cfg.get("league_sampling", "pfsp"),
                                      cfg.get("pfsp_power", 1.0))
            lg["pfsp_derived"] = True
        n_filled = sum(1 for u in hu if u is not None and u >= 0)
        lg["n_filled"] = n_filled
        lg["pfsp_entropy"] = entropy(lg["pfsp_p"]) if lg.get("pfsp_p") else None
        wr = []
        for w, g in zip(lg.get("hof_wins") or [], lg.get("hof_games") or []):
            wr.append(w / g if g and g > 0 else None)
        lg["hof_winrate"] = wr
    us = d.get("usage")
    if isinstance(us, dict):
        sp = sorted(us.get("species") or [], key=lambda x: -(x.get("brought") or 0))
        us = dict({k: v for k, v in us.items() if k not in ("species", "lead_pairs")}, species=sp[:USAGE_TOP],
                  n_species=len(sp))
    return dict(update=d.get("update"), elo=d.get("elo") or {}, eval=d.get("eval") or {}, league=lg, usage=us)


class DiagCache:
    """Per-run cache of summarize_diag over diagnostics/diag_<u>.json (re-read only when a file's mtime changes)."""

    def __init__(self):
        self._c: dict[str, tuple[float, dict]] = {}

    def summaries(self, run_dir, config=None):
        out = []
        for u in diagnostics_updates(run_dir):
            p = os.path.join(run_dir, "diagnostics", f"diag_{u}.json")
            try:
                mt = os.path.getmtime(p)
            except OSError:
                continue
            hit = self._c.get(p)
            if hit is None or hit[0] != mt:
                d = read_json(p)
                if not isinstance(d, dict):
                    continue
                hit = self._c[p] = (mt, summarize_diag(d, config))
            out.append(hit[1])
        return out


# ---------------------------------------------------------------------------------------------------- run discovery
def find_runs(root):
    """Run directories under `root` (any depth) holding a train_log.jsonl; skips elo / diagnostics / hidden dirs."""
    out = []
    root = os.path.abspath(root)
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not x.startswith(".") and x not in ("elo", "diagnostics", "replays"))
        if LOG in files:
            out.append(d)
    return out


def diagnostics_updates(run_dir):
    """Updates with a diagnostics/diag_<u>.json, ascending (extension point: league / behaviour pages)."""
    d = os.path.join(run_dir, "diagnostics")
    try:
        names = os.listdir(d)
    except OSError:
        return []
    us = [int(n[5:-5]) for n in names if n.startswith("diag_") and n.endswith(".json") and n[5:-5].isdigit()]
    return sorted(us)


@dataclass
class RunInfo:
    """Static-ish per-run files (re-read on every request; they are small)."""
    config: dict = field(default_factory=dict)
    heartbeat: dict | None = None
    sessions: list = field(default_factory=list)


def load_info(run_dir):
    return RunInfo(config=read_json(os.path.join(run_dir, "config.json"), {}) or {},
                   heartbeat=read_json(os.path.join(run_dir, "heartbeat.json")),
                   sessions=read_jsonl(os.path.join(run_dir, "sessions.jsonl")))
