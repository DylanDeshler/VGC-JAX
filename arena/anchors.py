"""Anchor bots and the match runner: any two anchors play N games on the local PS server.

Each anchor runs as its own process in its own venv (arena-venvs/<lib>, pins in arena/requirements-<lib>.txt) through
a small runner script (arena/runners/<lib>_runner.py; contract in arena/runners/common.py). A match between A and B
is two blocks of games, the same team pairs in both with the seats swapped: block 1 B accepts and A challenges (on
Showdown the challenger is p1), block 2 the reverse. Games are sequential (one battle at a time) to keep the shared
machine light. Stdlib only (no JAX).

    python -m arena.anchors list
    python -m arena.anchors match pikapro-sh pokeenv-random --games 6 [--pool md_v1] [--port 8791]

Teams come from a fixed pool (arena/teams/<pool>.jsonl); the pairs for a match are drawn with a seed derived from the
match's players and ``--seed``, so a rerun replays the same team pairs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import secrets
import subprocess
import sys
import tempfile
import threading
import time

from arena import results, server

ARENA = os.path.dirname(os.path.abspath(__file__))
VENVS = os.environ.get("ARENA_VENVS", os.path.join(server.WORKSPACE, "arena-venvs"))
RESULTS = os.path.join(ARENA, "results.jsonl")
PS_COMMIT = "dd7a835"

#: name -> (library, policy). The library picks venv, runner and requirements file.
ANCHORS = {
    "pikapro-random": ("pikapro", "random"),
    "pikapro-mbp": ("pikapro", "max_base_power"),
    "pikapro-sh": ("pikapro", "simple_heuristics"),
    "pokeenv-random": ("pokeenv", "random"),
    "pokeenv-mbp": ("pokeenv", "max_base_power"),
    "pokeenv-sh": ("pokeenv", "simple_heuristics"),
    "vgcbench-bc": ("vgcbench", "sample"),
}
LIB_PACKAGE = {"pikapro": "pikapro", "pokeenv": "poke-env"}
#: libraries whose identity is not one pip pin: VGC-Bench is its source commit (d79f953) plus the BC checkpoint
#: (results/saves_bc/seed1/100.zip, sha256 prefix); pins in arena/setup_vgcbench.sh and arena/runners/vgcbench_runner.py
LIB_VERSION = {"vgcbench": "vgc-bench==d79f953-bc100-57f5edca"}


def lib_version(lib: str) -> str:
    """The pinned version of the anchor's library, from arena/requirements-<lib>.txt (e.g. 'pikapro==0.3.0')."""
    if lib in LIB_VERSION:
        return LIB_VERSION[lib]
    pkg = LIB_PACKAGE[lib]
    for line in open(os.path.join(ARENA, f"requirements-{lib}.txt")):
        if line.strip().lower().startswith(pkg + "=="):
            return line.strip()
    raise ValueError(f"{pkg} not pinned in requirements-{lib}.txt")


def is_ckpt(name: str) -> bool:
    """A policy checkpoint spec (arena/runners/policy_runner.py): run:<dir>[@<update>] or random:<d>x<depth>[...]."""
    return name.startswith(("run:", "random:"))


def ckpt_player(spec: str) -> str:
    """The rating identity of a checkpoint spec, ckpt:<run>/<update> (the name arena/policy/agent.py gives it); a
    '+reveals' suffix (the reveals-only Bo1 belief) is kept in the name."""
    if spec.endswith("+reveals"):
        return ckpt_player(spec[: -len("+reveals")]) + "+reveals"
    if spec.startswith("random:"):
        parts = spec.split(":")[1:]
        d, depth = parts[0].split("x")
        s = next((p[1:] for p in parts[1:] if p.startswith("s")), "0")
        return f"ckpt:random-d{d}x{depth}-s{s}{'-open' if 'open' in parts[1:] else ''}"
    run, _, upd = spec[4:].partition("@")
    if not upd:
        import glob
        import re
        files = glob.glob(os.path.join(run, "params_*.msgpack")) + glob.glob(os.path.join(run, "elo", "params_*.msgpack"))
        us = [int(re.findall(r"params_(\d+)", f)[0]) for f in files]
        upd = str(max(us)) if us else "last"
    return f"ckpt:{os.path.basename(os.path.normpath(run))}/{upd}"


def record_path(path: str) -> str:
    """A path as recorded in results / the ladder: relative to the repo when it lies in the workspace (no home
    directories in committed records), else as given."""
    a = os.path.abspath(path)
    if os.path.isabs(path) and a.startswith(server.WORKSPACE + os.sep):
        return os.path.relpath(a, server.REPO)
    return path


def meta(name: str) -> dict:
    if is_ckpt(name):
        spec = name
        if name.startswith("run:"):
            run, at, upd = name[4:].partition("@")
            spec = f"run:{record_path(run)}{at}{upd}"
        return {"player": ckpt_player(name), "anchor": None, "version": "vgcjax-client", "spec": spec}
    lib, _ = ANCHORS[name]
    v = lib_version(lib)
    return {"player": f"{name}@{v.split('==')[1]}", "anchor": name, "version": v}


def load_pool(pool: str) -> list[dict]:
    return [json.loads(line) for line in open(os.path.join(ARENA, "teams", f"{pool}.jsonl")) if line.strip()]


def team_pairs(pool_rows: list[dict], n: int, seed_text: str) -> list[tuple[dict, dict]]:
    """n (team for A, team for B) pairs, distinct teams within a pair, deterministic in ``seed_text``."""
    rng = random.Random(int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16))
    return [tuple(rng.sample(pool_rows, 2)) for _ in range(n)]


def _memguard() -> bool:
    """scripts/memguard.sh is macOS-only (vm_stat, sysctl): used there unless ARENA_MEMGUARD=0; elsewhere (a Linux
    training box) only with ARENA_MEMGUARD=1."""
    v = os.environ.get("ARENA_MEMGUARD")
    return sys.platform == "darwin" if v is None else v == "1"


def _cmd(name: str, role: str, me: str, them: str, port: int, teams_file: str, games: int, seed: int, log_dir):
    lib, policy = ("policy", name) if is_ckpt(name) else ANCHORS[name]
    py = os.path.join(VENVS, lib, "bin", "python")
    if not os.path.exists(py):
        raise FileNotFoundError(f"{py} missing: set up the {lib} venv (arena/README.md)")
    cmd = [py, "-I", os.path.join(ARENA, "runners", f"{lib}_runner.py"), "--policy", policy, "--role", role,
           "--username", me, "--opponent", them, "--port", str(port), "--teams", teams_file, "--games", str(games),
           "--seed", str(seed)]
    if log_dir:
        cmd += ["--log-dir", log_dir]
    if is_ckpt(name) and _memguard():
        # the policy client imports JAX: under the memory guard (default cap 10 GB; ARENA_MEM_CAP_GB)
        cmd = ["env", f"MEM_CAP_GB={os.environ.get('ARENA_MEM_CAP_GB', '10')}", "bash",
               os.path.join(os.path.dirname(ARENA), "scripts", "memguard.sh")] + cmd
    return cmd


class _Proc:
    """A runner process whose stdout JSON events are collected on a thread."""

    def __init__(self, cmd, err_path):
        self.err = open(err_path, "ab")
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self.err, stdin=subprocess.DEVNULL,
                                  start_new_session=True, text=True)
        self.events, self.ready = [], threading.Event()
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in self.p.stdout:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            self.events.append(ev)
            if ev.get("event") == "ready":
                self.ready.set()

    def games(self):
        return [e for e in self.events if e.get("event") == "game"]

    def _descendants(self):
        try:
            out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
        except OSError:
            return []
        kids = {}
        for line in out.splitlines():
            pid, ppid = (int(x) for x in line.split())
            kids.setdefault(ppid, []).append(pid)
        todo, seen = [self.p.pid], []
        while todo:
            q = todo.pop()
            for c in kids.get(q, []):
                seen.append(c)
                todo.append(c)
        return seen

    def kill(self):
        for pid in self._descendants():         # memguard runs its command in its own process group
            try:
                os.kill(pid, 15)
            except OSError:
                pass
        if self.p.poll() is None:
            try:
                os.killpg(self.p.pid, 15)
                self.p.wait(5)
            except (OSError, subprocess.TimeoutExpired):
                os.killpg(self.p.pid, 9)
        self.err.close()


def _username(name: str) -> str:
    # PS names are at most 18 characters; a fresh suffix per block avoids stale sessions holding the name
    if is_ckpt(name):
        return "arckpt" + secrets.token_hex(3)
    return ("ar" + name.replace("-", "").replace("pokeenv", "pe").replace("pikapro", "pk"))[:12] + secrets.token_hex(2)


def play_block(chal: str, acc: str, chal_teams: list[dict], acc_teams: list[dict], port: int, work: str, seed: int,
               per_game_timeout: float = 180.0) -> tuple[list[dict], list[dict], str | None]:
    """``chal`` challenges ``acc`` len(chal_teams) times. Returns (challenger events, acceptor events, error)."""
    n = len(chal_teams)
    cu, au = _username(chal), _username(acc)
    files = {}
    for who, rows in (("c", chal_teams), ("a", acc_teams)):
        files[who] = os.path.join(work, f"teams_{who}_{cu}.jsonl")
        with open(files[who], "w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "packed": r["packed"]}) + "\n")
    logs = os.path.join(work, "logs")
    os.makedirs(logs, exist_ok=True)
    a = _Proc(_cmd(acc, "accept", au, cu, port, files["a"], n, seed, logs), os.path.join(work, f"{au}.err"))
    c = None
    err = None
    try:
        if not a.ready.wait(300):
            return [], a.games(), f"acceptor {acc} not ready (see {work}/{au}.err)"
        c = _Proc(_cmd(chal, "challenge", cu, au, port, files["c"], n, seed + 1, logs), os.path.join(work, f"{cu}.err"))
        deadline = time.time() + 60 + per_game_timeout * n
        one_gone = None   # a side that died (e.g. killed by memguard) leaves the other waiting: 30 s grace, then stop
        while time.time() < deadline and (c.p.poll() is None or a.p.poll() is None):
            if one_gone is None and (c.p.poll() is not None or a.p.poll() is not None):
                one_gone = time.time()
            if one_gone is not None and time.time() - one_gone > 30:
                break
            time.sleep(0.2)
        if c.p.poll() is None or a.p.poll() is None:
            gone = [w for w, p in (("challenger", c), ("acceptor", a)) if p.p.poll() not in (None, 0)]
            err = (f"block stopped after {len(c.games())}/{n} games: {' and '.join(gone)} exited early"
                   if gone else f"block timed out after {len(c.games())}/{n} games")
    finally:
        for p in (c, a):
            if p is not None:
                p.kill()
        time.sleep(0.2)
    return (c.games() if c else []), a.games(), err


def play_match(a: str, b: str, games: int, pool: str = "md_v1", port: int = server.DEFAULT_PORT, seed: int = 0,
               out: str = RESULTS, work: str | None = None, verbose: bool = True, extra: dict | None = None,
               pairs: list | None = None) -> list[dict]:
    """A vs B for ``games`` games (half with A as p1, half with B as p1, same team pairs), rows appended to ``out``.
    ``extra``: more row-level keys (e.g. {"ladder": version, "pairing": schedule id} from arena/rate.py and
    arena/ladder.py).

    ``pairs`` (a fixed schedule, arena/pairings.py): [(pair index, team_a row, team_b row), ...] replaces the seeded
    random pairs; ``games`` is then ignored (2 per pair): block 1 A is p1 with team_a, block 2 B is p1 with team_a
    (each pair's board played with the players in both seats). Each row records its ``pair`` index."""
    if not server.healthy(port):
        raise RuntimeError(f"no PS server on 127.0.0.1:{port}: python -m arena.server start --port {port}")
    ma, mb = meta(a), meta(b)
    if pairs is not None:
        return _play_scheduled(a, b, pairs, ma, mb, pool, port, seed, out, work, verbose, extra)
    rows_pool = load_pool(pool)
    n1 = (games + 1) // 2
    pairs = team_pairs(rows_pool, n1, f"{a}|{b}|{pool}|{seed}")
    match_id = f"{ma.get('spec', a)}-vs-{mb.get('spec', b)}-{results.now()}-{secrets.token_hex(2)}"
    work = work or tempfile.mkdtemp(prefix="arena-")
    os.makedirs(work, exist_ok=True)
    common = dict(format=server.FORMAT, ps=PS_COMMIT, pool=pool, match=match_id, **(extra or {}))
    rows = []
    blocks = [(a, b, [p[0] for p in pairs], [p[1] for p in pairs], ma, mb),
              (b, a, [p[1] for p in pairs[: games - n1]], [p[0] for p in pairs[: games - n1]], mb, ma)]
    for k, (chal, acc, ct, at, mc, mac) in enumerate(blocks):
        if not ct:
            continue
        ce, ae, err = play_block(chal, acc, ct, at, port, work, seed + 10 * k)
        by_room = {e["room"]: e for e in ae}
        for e in ce:
            other = by_room.get(e["room"], {"room": e["room"], "side": None})
            rows.append(results.merge(e, other, mc, mac, **common))
        if err:
            rows.append(dict(results.merge({"room": None}, {"room": None}, mc, mac, **common), note=err))
        if verbose:
            s = results.summary(rows)["totals"]
            print(f"[{match_id}] block {k + 1}: {chal} (p1) vs {acc}: {len(ce)} games{' ERROR ' + err if err else ''}"
                  f" | so far ok {s['ok']}/{s['games']} invalid {s['invalid']} fallbacks {s['fallbacks']}"
                  f" unknown_lines {s['unknown_lines']}", flush=True)
    results.append(out, rows)
    return rows


def _play_scheduled(a, b, pairs, ma, mb, pool, port, seed, out, work, verbose, extra) -> list[dict]:
    match_id = f"{ma.get('spec', a)}-vs-{mb.get('spec', b)}-{results.now()}-{secrets.token_hex(2)}"
    work = work or tempfile.mkdtemp(prefix="arena-")
    os.makedirs(work, exist_ok=True)
    common = dict(format=server.FORMAT, ps=PS_COMMIT, pool=pool, match=match_id, **(extra or {}))
    ta, tb = [p[1] for p in pairs], [p[2] for p in pairs]
    rows = []
    for k, (chal, acc, mc, mac) in enumerate(((a, b, ma, mb), (b, a, mb, ma))):
        if not pairs:
            break
        ce, ae, err = play_block(chal, acc, ta, tb, port, work, seed + 10 * k)
        by_room = {e["room"]: e for e in ae}
        todo = [(p[0], p[1]["id"], p[2]["id"]) for p in pairs]   # the block's boards, in order
        for e in ce:
            other = by_room.get(e["room"], {"room": e["room"], "side": None})
            row = results.merge(e, other, mc, mac, **common)
            key = ((row.get("p1") or {}).get("team_id"), (row.get("p2") or {}).get("team_id"))
            hit = next((t for t in todo if (t[1], t[2]) == key), None)
            if hit is not None:
                todo.remove(hit)
            row["pair"] = hit[0] if hit is not None else None
            rows.append(row)
        if err:
            rows.append(dict(results.merge({"room": None}, {"room": None}, mc, mac, **common), note=err, pair=None))
        if verbose:
            s = results.summary(rows)["totals"]
            print(f"[{match_id}] block {k + 1}: {chal} (p1) vs {acc}: {len(ce)} games, pairs "
                  f"{[p[0] for p in pairs]}{' ERROR ' + err if err else ''} | so far ok {s['ok']}/{s['games']} "
                  f"invalid {s['invalid']} fallbacks {s['fallbacks']} unknown_lines {s['unknown_lines']}", flush=True)
    results.append(out, rows)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m arena.anchors")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    m = sub.add_parser("match")
    m.add_argument("a", help="an anchor name or a checkpoint spec (run:<dir>[@u], random:<d>x<depth>[:s<seed>])")
    m.add_argument("b")
    m.add_argument("--games", type=int, default=6)
    m.add_argument("--pool", default="md_v1")
    m.add_argument("--port", type=int, default=server.DEFAULT_PORT)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", default=RESULTS)
    m.add_argument("--work", default=None, help="directory for team files, runner stderr and battle logs")
    x = ap.parse_args(argv)
    if x.cmd == "list":
        for name in ANCHORS:
            print(name, json.dumps(meta(name)))
        return 0
    for n in (x.a, x.b):
        if n not in ANCHORS and not is_ckpt(n):
            ap.error(f"{n!r}: not an anchor ({', '.join(sorted(ANCHORS))}) or a checkpoint spec")
    rows = play_match(x.a, x.b, x.games, x.pool, x.port, x.seed, x.out, x.work)
    print(json.dumps(results.summary(rows), indent=1))
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
