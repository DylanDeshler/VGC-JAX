"""Background arena rating of the trainer's eval snapshots (train/pilot_ppo.py --arena_every / --arena_games).

After an evaluation has saved {out_dir}/elo/params_<u>.msgpack, ``ArenaHook.on_eval(u)`` launches

    python -m arena rate run:<out_dir>@<u> --games G --out {out_dir}/arena/results.jsonl
        --json-out {out_dir}/arena/rate_<u>.json [--ladder L] [--estimate <previous anchored Elo>]

as a background subprocess on CPU (JAX_PLATFORMS=cpu, no visible GPU; its own session; output in
{out_dir}/arena/rate_<u>.log). At most one runs at a time: an eval that comes while the previous rating still runs is
skipped. Nothing here blocks training: ``poll()`` (called every update) only checks whether the process ended. When it
has, one line goes to train_log.jsonl (via the trainer's log_line) and the same fields into
diagnostics/diag_<u>.json (key "eval" plus the full result under "arena"):

    update                                    the rated snapshot's update (the line arrives later than its eval)
    eval/anchored_elo, eval/anchored_elo_se   rating and SE on the ladder scale (the SE is se_used: the team-pair
                                              cluster bootstrap SE, floored by the analytic one; arena/ladder.py)
    eval/anchored_elo_se_analytic             the analytic (per-game binomial) SE
    eval/anchored_elo_se_boot                 the raw team-pair cluster bootstrap SE
    eval/anchored_pairs, eval/anchored_pairing  team-pair clusters behind the fit; the ladder's pairing schedule id
    eval/anchored_ladder                      the ladder version the rating refers to (r<rev>-<hash>)
    eval/anchored_games                       games behind the fit (this player's, all sessions in the results file)
    eval/anchored_extrapolated                1 if above the top rung (promote a new reference), else 0
    eval/anchored_promotable                  1 if it qualifies as a new rung near the top (arena promote), else 0
    eval/anchored_vs/<player>/score, /games   score and games against each reference played
    eval/anchored_problems/<k>                client problem counts of the session (fallbacks, invalid, ...)
    eval/anchored_seconds                     wall time of the rating
    arena/logged_at_update                    the trainer's update when the result was logged

If the arena is not usable (no arena venvs, no server on the port, arena package missing) the hook prints one warning
per distinct reason and skips; it re-checks at the next eligible eval, so starting the server later turns it on.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arena_problem(port: int) -> str | None:
    """Why the arena cannot rate right now (None when it can): venvs, server."""
    try:
        if REPO not in sys.path:
            sys.path.insert(0, REPO)
        from arena import anchors, server
    except Exception as e:  # noqa: BLE001 (any import failure means no arena)
        return f"arena package not importable ({e})"
    for lib in ("policy", "pikapro", "pokeenv"):
        py = os.path.join(anchors.VENVS, lib, "bin", "python")
        if not os.path.exists(py):
            return f"arena venv missing: {py} (arena/README.md, Setup)"
    if not server.healthy(port):
        return f"no arena PS server on 127.0.0.1:{port} (python -m arena.server start --port {port})"
    return None


class ArenaHook:
    def __init__(self, out_dir: str, every: int, games: int, log_fn, ladder: str = "", port: int = 8791,
                 python: str = sys.executable, popen=subprocess.Popen, check=arena_problem, print_fn=print,
                 clock=time.time):
        self.out_dir, self.every, self.games, self.log_fn = out_dir, int(every), int(games), log_fn
        self.ladder, self.port, self.python = ladder, port, python
        self.popen, self.check, self.print, self.clock = popen, check, print_fn, clock
        self.dir = os.path.join(out_dir, "arena")
        self.n_evals = 0
        self.proc = None          # (Popen, update, json path, log path, log file, t0)
        self.warned: set = set()
        self.last_elo = None
        self.launched, self.skipped, self.completed, self.failed = [], [], [], []

    @property
    def enabled(self) -> bool:
        return self.every > 0

    def busy(self) -> bool:
        return self.proc is not None and self.proc[0].poll() is None

    def _warn(self, msg: str):
        if msg not in self.warned:
            self.warned.add(msg)
            self.print(f"arena: WARNING {msg}; anchored rating skipped")

    def command(self, update: int, json_path: str) -> list[str]:
        cmd = [self.python, "-m", "arena", "rate", f"run:{os.path.abspath(self.out_dir)}@{update}",
               "--games", str(self.games), "--out", os.path.join(os.path.abspath(self.dir), "results.jsonl"),
               "--json-out", json_path, "--port", str(self.port),
               "--work", os.path.join(os.path.abspath(self.dir), f"work_{update}")]
        if self.ladder:
            cmd += ["--ladder", os.path.abspath(self.ladder)]
        if self.last_elo is not None:
            cmd += ["--estimate", f"{self.last_elo:.1f}"]
        return cmd

    def on_eval(self, update: int, current_update: int | None = None) -> bool:
        """Called after evaluate(update) saved the snapshot. Launches a rating every ``every`` evals; returns whether
        one was launched."""
        if not self.enabled:
            return False
        self.poll(current_update if current_update is not None else update)
        self.n_evals += 1
        if self.n_evals % self.every:
            return False
        if self.busy():
            self.skipped.append(update)
            self.print(f"arena: rating of update {self.proc[1]} still running; update {update} not rated")
            return False
        why = self.check(self.port)
        if why:
            self._warn(why)
            return False
        os.makedirs(self.dir, exist_ok=True)
        json_path = os.path.join(os.path.abspath(self.dir), f"rate_{update}.json")
        log_path = os.path.join(self.dir, f"rate_{update}.log")
        if os.path.exists(json_path):
            os.remove(json_path)
        env = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1")
        env.pop("VIRTUAL_ENV", None)
        logf = open(log_path, "ab")
        try:
            p = self.popen(self.command(update, json_path), cwd=REPO, env=env, stdout=logf, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as e:
            logf.close()
            self._warn(f"could not start the arena rating ({e})")
            return False
        self.proc = (p, update, json_path, log_path, logf, self.clock())
        self.launched.append(update)
        self.print(f"arena: rating update {update} in the background ({self.games} games max; log {log_path})")
        return True

    def poll(self, current_update: int) -> dict | None:
        """Non-blocking: if the running rating has ended, log its result. Returns the log entry (or None)."""
        if self.proc is None or self.proc[0].poll() is None:
            return None
        return self._finish(current_update)

    def close(self, current_update: int, timeout: float = 1800.0) -> dict | None:
        """At the end of training: wait (up to ``timeout`` s) for a running rating and log it."""
        if self.proc is None:
            return None
        p = self.proc[0]
        try:
            p.wait(timeout)
        except subprocess.TimeoutExpired:
            self.print(f"arena: rating of update {self.proc[1]} still running after {timeout:.0f}s; not waiting "
                       f"(its result will be in {self.proc[2]})")
            return None
        return self._finish(current_update)

    def _finish(self, current_update: int) -> dict | None:
        p, update, json_path, log_path, logf, t0 = self.proc
        self.proc = None
        logf.close()
        rc = p.returncode if p.returncode is not None else p.poll()
        res = None
        if rc == 0 and os.path.exists(json_path):
            try:
                res = json.load(open(json_path))
            except ValueError:
                res = None
        if res is None:
            self.failed.append(update)
            tail = ""
            try:
                tail = open(log_path, errors="replace").read()[-600:]
            except OSError:
                pass
            self.print(f"arena: rating of update {update} failed (exit {rc}); see {log_path}\n{tail}")
            return None
        entry = self.entry(update, res, current_update, self.clock() - t0)
        self.last_elo = res["elo"]
        self.completed.append(update)
        self.log_fn(entry)
        self._write_diag(update, entry, res)
        self.print(f"arena: update {update}: anchored Elo {res['elo']:.0f} +- {entry['eval/anchored_elo_se']:.0f} "
                   f"(analytic {res['se']:.0f}; {res['games']} games, "
                   f"ladder {res['ladder']})" + ("; EXTRAPOLATED above the top rung" if res.get("extrapolated") else ""))
        return entry

    @staticmethod
    def entry(update: int, res: dict, current_update: int, seconds: float) -> dict:
        se_used = res.get("se_used", res["se"])
        e = {"update": update, "eval/anchored_elo": res["elo"], "eval/anchored_elo_se": se_used,
             "eval/anchored_elo_se_analytic": res["se"], "eval/anchored_elo_se_boot": res.get("se_boot"),
             "eval/anchored_pairs": res.get("clusters"), "eval/anchored_pairing": res.get("pairing"),
             "eval/anchored_ladder": res["ladder"], "eval/anchored_games": res["games"],
             "eval/anchored_extrapolated": int(bool(res.get("extrapolated"))),
             "eval/anchored_promotable": int(bool((res.get("promotion") or {}).get("offer"))),
             "eval/anchored_seconds": seconds, "arena/logged_at_update": current_update}
        for opp, v in res.get("vs", {}).items():
            e[f"eval/anchored_vs/{opp}/score"] = v["score"]
            e[f"eval/anchored_vs/{opp}/games"] = v["games"]
        for k, v in (res.get("problems") or {}).items():
            e[f"eval/anchored_problems/{k}"] = v
        return e

    def _write_diag(self, update: int, entry: dict, res: dict):
        path = os.path.join(self.out_dir, "diagnostics", f"diag_{update}.json")
        if not os.path.exists(path):
            return
        try:
            d = json.load(open(path))
        except ValueError:
            return
        d.setdefault("eval", {}).update({k: v for k, v in entry.items() if k.startswith("eval/")})
        d["arena"] = res
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(d, f, indent=1)
        os.replace(tmp, path)
