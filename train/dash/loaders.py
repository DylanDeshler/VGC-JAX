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
    return dict(ratings=ratings, se=se, curve=curve, bots=bots,
                games=dict(n_records=len(games), total_games=total, per_player=per_player,
                           pairs=sorted(pairs.values(), key=lambda x: (x["a"], x["b"]))))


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
