"""Local Pokémon Showdown server for the arena: a copy of the pinned oracle/ps tree, run with --no-security.

oracle/ps is never modified or run: running PS writes logs/, databases and config into its tree, so the server runs
from a copy (default ../ps-server next to the repo; rsync of oracle/ps without .git). The copy's config/config.js gets
an appended arena block: bind 127.0.0.1 only (``--bind`` / env ARENA_BIND overrides it per server process), no chat
throttle / IP checks, no backdoor, no join/battle reports.

    python -m arena.server start [--port 8791]     # copies the tree on first use, starts, waits until ready
    python -m arena.server status [--port 8791]
    python -m arena.server stop [--port 8791]

Never point anything here at the public Showdown servers; the arena only ever talks to 127.0.0.1.
Stdlib only (no JAX): safe to run from the project env.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE = os.path.dirname(REPO)
DEFAULT_PORT = 8791
DEFAULT_TREE = os.environ.get("ARENA_PS_TREE", os.path.join(WORKSPACE, "ps-server"))
FORMAT = "gen9championsvgc2026regmd"
CONFIG_MARK = "// ---- arena overrides (arena/server.py) ----"
CONFIG_BLOCK = f"""
{CONFIG_MARK}
exports.bindaddress = '127.0.0.1';
exports.nothrottle = true;
exports.noipchecks = true;
exports.backdoor = false;
exports.reportjoins = false;
exports.reportbattles = false;
"""
# Appended separately so trees configured before it get it too: the bind address comes from the environment of the
# server process (arena.server start --bind / python -m arena play --bind), default 127.0.0.1 as above.
BIND_MARK = "// ---- arena bind override (arena/server.py) ----"
BIND_BLOCK = f"""
{BIND_MARK}
if (process.env.ARENA_BIND) exports.bindaddress = process.env.ARENA_BIND;
"""
DEFAULT_BIND = "127.0.0.1"


def _source_tree() -> str:
    """The pinned PS checkout to copy: env ARENA_PS_SOURCE, else oracle/ps here, else the main checkout's (a git
    worktree has an empty submodule dir)."""
    cands = [os.environ.get("ARENA_PS_SOURCE"), os.path.join(REPO, "oracle", "ps"),
             os.path.join(WORKSPACE, "vgc-jax", "oracle", "ps")]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "dist", "sim", "index.js")):
            return c
    raise FileNotFoundError("no built PS tree found (oracle/ps/dist missing); run `make oracle` or set ARENA_PS_SOURCE")


def ensure_tree(tree: str = DEFAULT_TREE) -> str:
    """Copy the pinned PS tree to ``tree`` if it is not there yet, and append the arena config block once."""
    if not os.path.exists(os.path.join(tree, "pokemon-showdown")):
        src = _source_tree()
        subprocess.run(["rsync", "-a", "--exclude", ".git", src.rstrip("/") + "/", tree.rstrip("/") + "/"], check=True)
    cfg = os.path.join(tree, "config", "config.js")
    if not os.path.exists(cfg):
        with open(os.path.join(tree, "config", "config-example.js")) as f, open(cfg, "w") as g:
            g.write(f.read())
    with open(cfg) as f:
        text = f.read()
    if CONFIG_MARK not in text:
        with open(cfg, "a") as f:
            f.write(CONFIG_BLOCK)
        text += CONFIG_BLOCK
    if BIND_MARK not in text:
        with open(cfg, "a") as f:
            f.write(BIND_BLOCK)
    return tree


def _pidfile(tree: str, port: int) -> str:
    return os.path.join(tree, "logs", f"arena-{port}.pid")


def logfile(tree: str, port: int) -> str:
    return os.path.join(tree, "logs", f"arena-{port}.log")


def _bindfile(tree: str, port: int) -> str:
    return os.path.join(tree, "logs", f"arena-{port}.bind")


def local_host(bind: str | None) -> str:
    """The address a client on this machine reaches a server bound to ``bind`` at: 127.0.0.1 for loopback / all
    interfaces, else the bound address itself."""
    if not bind or bind in ("0.0.0.0", "::", "localhost") or bind.startswith("127."):
        return "127.0.0.1"
    return bind


def running_bind(port: int = DEFAULT_PORT, tree: str = DEFAULT_TREE) -> str:
    """The bind address the arena server on ``port`` was started with (127.0.0.1 if it did not record one)."""
    try:
        return open(_bindfile(tree, port)).read().strip() or DEFAULT_BIND
    except OSError:
        return DEFAULT_BIND


def healthy(port: int = DEFAULT_PORT, timeout: float = 2.0, host: str = "127.0.0.1") -> bool:
    """The server answers HTTP on host:port (its static index; the websocket lives on the same port)."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/", timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def _pid(tree: str, port: int):
    try:
        pid = int(open(_pidfile(tree, port)).read().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def start(port: int = DEFAULT_PORT, tree: str = DEFAULT_TREE, wait: float = 60.0, bind: str | None = None) -> int:
    """Start the server (its own process group) and wait until it answers; returns the pid. Reuses a running one.

    ``bind``: the address it listens on (default 127.0.0.1, this machine only; ``0.0.0.0`` = every interface, e.g. for
    friends on the LAN). A running server is reused whatever its bind when ``bind`` is None; with an explicit ``bind``
    only if it was started with that one (else RuntimeError: stop it first, or use another port)."""
    tree = ensure_tree(tree)
    pid = _pid(tree, port)
    if pid and healthy(port, host=local_host(running_bind(port, tree))):
        if bind is not None and running_bind(port, tree) != bind:
            raise RuntimeError(f"the arena server on port {port} runs with bind {running_bind(port, tree)}, not {bind}: "
                               f"`python -m arena.server stop --port {port}` first, or use another --port")
        return pid
    bind = bind or DEFAULT_BIND
    host = local_host(bind)
    if healthy(port, host=host) or healthy(port):
        raise RuntimeError(f"port {port} already serves something not started by arena.server")
    os.makedirs(os.path.join(tree, "logs"), exist_ok=True)
    log = open(logfile(tree, port), "ab")
    # --skip-build: never rebuild dist (the copy mirrors the pinned build); --no-security: local names, no login server
    p = subprocess.Popen(["node", "pokemon-showdown", "start", "--skip-build", "--no-security", str(port)], cwd=tree,
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                         env={**os.environ, "ARENA_BIND": bind})
    with open(_pidfile(tree, port), "w") as f:
        f.write(str(p.pid))
    with open(_bindfile(tree, port), "w") as f:
        f.write(bind)
    t0 = time.time()
    while time.time() - t0 < wait:
        if p.poll() is not None:
            raise RuntimeError(f"server exited with {p.returncode}; see {logfile(tree, port)}")
        if healthy(port, host=host):
            return p.pid
        time.sleep(0.5)
    stop(port, tree)
    raise TimeoutError(f"server not ready after {wait}s; see {logfile(tree, port)}")


def stop(port: int = DEFAULT_PORT, tree: str = DEFAULT_TREE) -> bool:
    """Stop the server's process group (SIGTERM, then SIGKILL after 5 s). Returns whether one was running."""
    pid = _pid(tree, port)
    if pid is None:
        return False
    try:
        os.killpg(pid, signal.SIGTERM)
        for _ in range(50):
            time.sleep(0.1)
            os.kill(pid, 0)
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass
    for f in (_pidfile(tree, port), _bindfile(tree, port)):
        try:
            os.remove(f)
        except OSError:
            pass
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m arena.server")
    ap.add_argument("command", choices=("start", "stop", "status"))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--tree", default=DEFAULT_TREE)
    ap.add_argument("--bind", default=None, help="listen address (default 127.0.0.1; 0.0.0.0 = all interfaces)")
    a = ap.parse_args(argv)
    if a.command == "start":
        pid = start(a.port, a.tree, bind=a.bind)
        print(f"PS server pid {pid} on {a.bind or DEFAULT_BIND}:{a.port} (tree {a.tree}, log {logfile(a.tree, a.port)})")
    elif a.command == "stop":
        print("stopped" if stop(a.port, a.tree) else "not running")
    else:
        b = running_bind(a.port, a.tree)
        ok = healthy(a.port, host=local_host(b))
        print(f"{b}:{a.port} {'healthy' if ok else 'not answering'} (pid {_pid(a.tree, a.port)})")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
