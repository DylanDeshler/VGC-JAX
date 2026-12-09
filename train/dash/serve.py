"""Training dashboard server (docs/design/13-training-dashboard.md): stdlib http.server, bound to 127.0.0.1, no JAX.

Scans --runs recursively for run directories (any directory holding a train_log.jsonl), tails each train_log.jsonl
incrementally by byte offset and serves a JSON API plus the static frontend in train/dash/web/.

  GET /api/runs                          every run: status, latest update / hours / Elo (+ sparkline), throughput,
                                         memory headroom, open alerts
  GET /api/run?run=<id>                  config.json, sessions.jsonl, heartbeat, status, segments, alerts,
                                         diagnostics updates, alert thresholds
  GET /api/log?run=<id>&offset=<bytes>   train_log lines starting at or after byte <offset> (each with '_seg', its
                                         session segment), next_offset, reset (the client must drop what it has),
                                         segments (with 'cutoff': later sessions win on overlapping updates)
  GET /api/elo?run=<id>                  latest Bradley-Terry fit: ratings, SE, snapshot curve, bots, game aggregates
  GET /api/alerts?run=<id>               core alert rules (train/dash/alerts.py)
  GET /api/diag?run=<id>&update=<u>      diagnostics/diag_<u>.json (full: usage species / lead pairs)
  GET /api/diags?run=<id>                every evaluation's compact summary (loaders.summarize_diag: Elo fit at that
                                         eval, eval results, league + PFSP weights / entropy, top species usage) and
                                         `evals`: per (update, opponent) results with Wilson 95% CIs
  GET /api/replays?run=<id>&<filters>    replays/index.jsonl rows matching update_min / update_max, opponent, outcome,
                                         turns_min / turns_max, end_reason, errors=1, species, swing_min (newest
                                         first) + facets over all rows (train/dash/replay.py query)
  GET /api/replay?run=<id>&id=<battle>   one battle materialised to battle.json (train/dash/replay.py; cached next to
                                         its npz)
  GET /api/replay_belief?run=<id>        Bo1 belief calibration over the captured battles (true-skeleton posterior
                                         by turn, top-skeleton reliability)

Run ids are run directories relative to --runs ('/'-separated). Non-finite floats are sent as null.

$ uv run python train/dash/fetch_assets.py                     # once: pinned ECharts into train/dash/web/vendor/
$ uv run python train/dash/serve.py --runs runs --port 8765    # then open http://127.0.0.1:8765/
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from train.dash import alerts as AL  # noqa: E402
from train.dash import loaders as L  # noqa: E402
from train.dash import replay as RPL  # noqa: E402
from train import replays as RP  # noqa: E402

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
SPARK_POINTS = 40


class Store:
    """Run discovery + per-run incremental log caches (thread-safe)."""

    def __init__(self, root, rescan_s=10.0):
        self.root = os.path.abspath(root)
        self.rescan_s = rescan_s
        self._lock = threading.Lock()
        self._runs: dict[str, str] = {}
        self._logs: dict[str, L.RunLog] = {}
        self._run_locks: dict[str, threading.Lock] = {}
        self._scanned = 0.0
        self.diags = L.DiagCache()

    def run_ids(self):
        with self._lock:
            if time.time() - self._scanned > self.rescan_s:
                runs = {}
                for d in L.find_runs(self.root):
                    rid = os.path.relpath(d, self.root).replace(os.sep, "/")
                    runs[os.path.basename(d) if rid == "." else rid] = d
                self._runs = runs
                self._scanned = time.time()
            return sorted(self._runs)

    def path(self, rid):
        self.run_ids()
        return self._runs.get(rid)

    def log(self, rid):
        """The run's RunLog, refreshed (None for an unknown id); the caller holds no lock afterwards."""
        d = self.path(rid)
        if d is None:
            return None, None
        with self._lock:
            lg = self._logs.get(rid)
            if lg is None:
                lg = self._logs[rid] = L.RunLog(d)
                self._run_locks[rid] = threading.Lock()
            lk = self._run_locks[rid]
        with lk:
            lg.refresh()
        return lg, lk


def _log_mtime(run_dir):
    try:
        return os.path.getmtime(os.path.join(run_dir, L.LOG))
    except OSError:
        return None


def run_state(store, rid, now=None):
    """(run dir, RunLog, metric lines, eval lines, RunInfo, status, alerts) of one run."""
    now = time.time() if now is None else now
    lg, lk = store.log(rid)
    if lg is None:
        return None
    d = store.path(rid)
    with lk:
        metrics, evals = lg.split()
        segments = [s.to_json() for s in lg.segments]
    info = L.load_info(d)
    status = AL.run_status(metrics, evals, info.heartbeat, now, _log_mtime(d))
    elo = L.load_elo(d)
    with store._lock:
        diags = store.diags.summaries(d, info.config)
    alerts = AL.evaluate(metrics, evals, info.config, status, elo=elo, diags=diags)
    return dict(dir=d, log=lg, metrics=metrics, evals=evals, info=info, status=status, alerts=alerts,
                segments=segments, elo=elo, diags=diags)


def _last(rows, key):
    for r in reversed(rows):
        v = r.get(key)
        if L.finite(v):
            return v
    return None


def run_summary(store, rid):
    st = run_state(store, rid)
    m, ev = st["metrics"], st["evals"]
    elo = st["elo"]
    curve = elo["curve"]
    step = max(1, len(curve) // SPARK_POINTS)
    spark = [[c["update"], c["elo"]] for c in curve[::step]]
    if curve and (not spark or spark[-1][0] != curve[-1]["update"]):
        spark.append([curve[-1]["update"], curve[-1]["elo"]])
    last_any = max(m + ev, key=lambda r: (r.get("ts") or 0, r.get("update") or 0), default={})
    host_frac, host_avail = None, None
    for r in sorted(m + ev, key=lambda r: (r.get("ts") or 0, r.get("update") or 0), reverse=True):
        host_frac, host_avail = AL.host_mem_frac(r)
        if host_frac is not None:
            break
    gpu_peak, gpu_lim = _last(m, "gpu/peak_bytes_in_use"), _last(m, "gpu/bytes_limit")
    hb = st["info"].heartbeat or {}
    cfg = st["info"].config
    return dict(
        id=rid, name=os.path.basename(st["dir"]), status=st["status"],
        update=max(hb.get("update") or 0, last_any.get("update") or 0) or None,
        total_updates=cfg.get("total_updates"), recipe=cfg.get("recipe"), env=cfg.get("env"),
        train_hours=_last(m, "train_hours"), wall_hours=_last(m + ev, "wall_hours"),
        env_steps=_last(m, "env_steps"), battles_per_sec=_last(m, "battles_per_sec"),
        env_steps_per_sec=_last(m, "env_steps_per_sec"),
        elo=curve[-1]["elo"] if curve else None, elo_se=curve[-1]["se"] if curve else None,
        elo_update=curve[-1]["update"] if curve else None,
        elo_heuristic=(elo["bots"].get("heuristic") or {}).get("elo"), elo_spark=spark,
        host_mem_frac=host_frac, host_avail_gb=host_avail,
        gpu_mem_frac=(gpu_peak / gpu_lim) if gpu_peak is not None and gpu_lim else None,
        n_sessions=len(st["segments"]), last_ts=last_any.get("ts"),
        alerts=[a.to_json() for a in st["alerts"]])


class Handler(BaseHTTPRequestHandler):
    store: Store = None   # set by main
    server_version = "vgc-dash/0.1"

    def log_message(self, fmt, *args):   # quiet: only errors
        if len(args) > 1 and isinstance(args[1], str) and args[1].startswith(("4", "5")):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---- responses
    def _send(self, code, body, ctype, cache="no-store", encoding=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        body = json.dumps(L.sanitize(obj), separators=(",", ":"), allow_nan=False).encode()
        if len(body) > 64 * 1024 and "gzip" in (self.headers.get("Accept-Encoding") or ""):
            import gzip
            return self._send(code, gzip.compress(body, 5), "application/json", encoding="gzip")
        self._send(code, body, "application/json")

    def _err(self, code, msg):
        self._json({"error": msg}, code)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        try:
            if u.path.startswith("/api/"):
                return self._api(u.path[5:], q)
            return self._static(u.path)
        except BrokenPipeError:
            pass
        except Exception as e:   # noqa: BLE001 -- report, keep serving
            import traceback
            traceback.print_exc()
            try:
                self._err(500, f"{type(e).__name__}: {e}")
            except OSError:
                pass

    # ---- API
    def _api(self, name, q):
        s = self.store
        if name == "runs":
            return self._json({"root": s.root, "now": time.time(),
                               "runs": [run_summary(s, rid) for rid in s.run_ids()]})
        rid = q.get("run")
        if rid is None or s.path(rid) is None:
            return self._err(404, f"unknown run {rid!r}")
        if name == "run":
            st = run_state(s, rid)
            info = st["info"]
            return self._json(dict(id=rid, dir=st["dir"], config=info.config, sessions=info.sessions,
                                   heartbeat=info.heartbeat, status=st["status"], segments=st["segments"],
                                   alerts=[a.to_json() for a in st["alerts"]],
                                   diagnostics=L.diagnostics_updates(st["dir"]), thresholds=AL.THRESHOLDS,
                                   now=time.time()))
        if name == "log":
            try:
                off = int(q.get("offset", 0))
            except ValueError:
                return self._err(400, "offset must be an integer")
            lg, lk = s.log(rid)
            with lk:
                recs, reset = lg.since(max(off, 0))
                return self._json(dict(offset=0 if reset else off, next_offset=lg.next_offset, reset=reset,
                                       records=recs, segments=[x.to_json() for x in lg.segments]))
        if name == "elo":
            return self._json(L.load_elo(s.path(rid)))
        if name == "alerts":
            st = run_state(s, rid)
            return self._json(dict(status=st["status"], alerts=[a.to_json() for a in st["alerts"]]))
        if name == "diags":
            st = run_state(s, rid)
            return self._json(dict(diags=st["diags"], evals=L.eval_table(st["evals"])))
        if name == "diag":
            try:
                upd = int(q.get("update", ""))
            except ValueError:
                return self._err(400, "update must be an integer")
            d = L.read_json(os.path.join(s.path(rid), "diagnostics", f"diag_{upd}.json"))
            return self._json(d) if d is not None else self._err(404, f"no diagnostics at update {upd}")
        if name == "replays":
            rows = RP.read_index(s.path(rid))
            sel = RPL.query(rows, q)
            sel.sort(key=lambda r: (-r["update"], r["opponent"], r["env"]))
            return self._json(dict(rows=sel, total=len(rows), facets=RPL.facets(rows)))
        if name == "replay":
            bid = q.get("id", "")
            row = next((r for r in RP.read_index(s.path(rid)) if r["id"] == bid), None)
            if row is None:
                return self._err(404, f"no replay {bid!r}")
            root = os.path.realpath(os.path.join(s.path(rid), RP.REPLAYS))
            path = os.path.realpath(os.path.join(root, row["file"]))
            if not path.startswith(root + os.sep) or not os.path.isfile(path):
                return self._err(404, f"replay file missing for {bid!r} (pruned?)")
            if path.endswith(".battle.json"):                   # pre-built (train/dash/oracle_fixture.py)
                with open(path) as f:
                    b = json.load(f)
            else:
                b = RPL.cached(path)
            b["meta"].update({k: row[k] for k in ("id", "file") if k in row})
            return self._json(b)
        if name == "replay_belief":
            return self._json(RPL.belief_calibration(s.path(rid), RP.read_index(s.path(rid))))
        return self._err(404, f"unknown endpoint {name!r}")

    # ---- static files (train/dash/web only)
    def _static(self, path):
        rel = path.lstrip("/") or "index.html"
        full = os.path.realpath(os.path.join(WEB, rel))
        if not full.startswith(os.path.realpath(WEB) + os.sep) or not os.path.isfile(full):
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if full.endswith((".js", ".mjs")):
            ctype = "text/javascript"
        with open(full, "rb") as f:
            body = f.read()
        # vendor code and the replay viewer's sprites / dex data are browser-cached (fetched once per browser)
        cache = "max-age=604800" if "/assets/sprites/" in full else "max-age=86400" if (
            "/vendor/" in full or "/assets/" in full) else "no-cache"
        self._send(200, body, ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""), cache)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default="runs", help="directory scanned recursively for run dirs (train_log.jsonl)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="bind address (keep 127.0.0.1; reach it via a port-forward)")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.runs):
        ap.error(f"--runs {a.runs!r} is not a directory")
    Handler.store = Store(a.runs)
    if not os.path.exists(os.path.join(WEB, "vendor", "echarts.min.js")):
        print("note: train/dash/web/vendor/echarts.min.js missing; run `uv run python train/dash/fetch_assets.py`",
              file=sys.stderr)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print(f"dashboard: http://{a.host}:{a.port}/  (runs under {os.path.abspath(a.runs)}: "
          f"{len(Handler.store.run_ids())} found)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
