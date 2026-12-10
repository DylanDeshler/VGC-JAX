"""Rate a remote training run's snapshots on the local arena ladder (the trainer's arena hook, run from another machine).

The GPU box has no Showdown / bot venvs, so its run has arena ratings off. This loop runs where the arena works (the
Mac). Every --interval seconds it lists the run's evaluation snapshots on the remote box over ssh, mirrors the newest
unrated one (config.json + params_<u>.msgpack) into --local_run, rates it with `python -m arena rate` (under
scripts/memguard.sh), and appends the result line to {local_run}/arena/remote.jsonl and to the remote run's
arena/remote.jsonl, where the dashboard reads it. Line format = train/arena_hook.py ArenaHook.entry (+ ts). One rating
at a time; when it falls behind it rates the newest snapshot and skips the ones in between.

    uv run python scripts/gpu/arena_remote.py --ssh "root@216.81.248.113 -p 13315" \
        --remote_run /workspace/vgc/runs/pilot/md_ppo_n2048 --local_run ../runs_gpu/md_ppo_n2048 [--games 60]

Needs the arena server up (`python -m arena.server start`) and the arena venvs (arena/README.md, Setup).
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from train.arena_hook import ArenaHook  # noqa: E402

SSH_OPTS = ["-o", "PubkeyAcceptedAlgorithms=+ssh-ed25519", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=30"]


def ssh_parts(spec):
    """'user@host -p PORT' -> (destination, port)."""
    toks = shlex.split(spec)
    port = toks[toks.index("-p") + 1] if "-p" in toks else "22"
    return toks[0], port


def remote(dest, port, cmd, stdin=None):
    r = subprocess.run(["ssh", *SSH_OPTS, "-p", port, dest, cmd], input=stdin, capture_output=True, text=True,
                       timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"ssh failed ({r.returncode}): {r.stderr.strip()[-300:]}")
    return r.stdout


def fetch(dest, port, src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    subprocess.run(["scp", "-q", *SSH_OPTS, "-P", port, f"{dest}:{src}", dst], check=True, timeout=600)


def rated(local_run):
    p = os.path.join(local_run, "arena", "remote.jsonl")
    if not os.path.exists(p):
        return {}
    out = {}
    for ln in open(p):
        if ln.strip():
            d = json.loads(ln)
            out[int(d["update"])] = d
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssh", required=True, help='"user@host -p PORT"')
    ap.add_argument("--remote_run", required=True)
    ap.add_argument("--local_run", required=True)
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--mem_cap_gb", default="7")
    ap.add_argument("--once", action="store_true", help="rate at most one snapshot, then exit")
    a = ap.parse_args(argv)
    dest, port = ssh_parts(a.ssh)
    local = os.path.abspath(a.local_run)
    adir = os.path.join(local, "arena")
    os.makedirs(adir, exist_ok=True)
    while True:
        try:
            ls = remote(dest, port, f"ls {shlex.quote(a.remote_run)}/elo/ 2>/dev/null; "
                                    f"cat {shlex.quote(a.remote_run)}/heartbeat.json 2>/dev/null")
            snaps = sorted({int(m) for m in re.findall(r"params_(\d+)\.msgpack", ls)})
            cur = re.search(r'"update":\s*(\d+)', ls)
            cur = int(cur.group(1)) if cur else None
            done = rated(local)
            todo = [u for u in snaps if u not in done]
            if todo:
                u = todo[-1]                                               # newest first; skip the backlog
                fetch(dest, port, f"{a.remote_run}/config.json", os.path.join(local, "config.json"))
                fetch(dest, port, f"{a.remote_run}/elo/params_{u}.msgpack",
                      os.path.join(local, "elo", f"params_{u}.msgpack"))
                json_path = os.path.join(adir, f"rate_{u}.json")
                cmd = ["bash", os.path.join(ROOT, "scripts", "memguard.sh"), sys.executable, "-m", "arena", "rate",
                       f"run:{local}@{u}", "--games", str(a.games), "--out", os.path.join(adir, "results.jsonl"),
                       "--json-out", json_path, "--work", os.path.join(adir, f"work_{u}")]
                prev = [d for k, d in sorted(done.items()) if k < u]
                if prev:
                    cmd += ["--estimate", f"{prev[-1]['eval/anchored_elo']:.1f}"]
                print(f"[{time.strftime('%H:%M:%S')}] rating update {u} ({len(todo) - 1} older unrated skipped)",
                      flush=True)
                t0 = time.time()
                with open(os.path.join(adir, f"rate_{u}.log"), "w") as logf:
                    rc = subprocess.run(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, MEM_CAP_GB=a.mem_cap_gb)).returncode
                if rc != 0 or not os.path.exists(json_path):
                    tail = open(os.path.join(adir, f"rate_{u}.log"), errors="replace").read()[-800:]
                    print(f"rating of update {u} failed (exit {rc}):\n{tail}", flush=True)
                    if "memguard" in tail and "kill" in tail.lower():
                        print("memguard killed the rating: stopping (do not restart without the user)", flush=True)
                        return 3
                else:
                    res = json.load(open(json_path))
                    e = ArenaHook.entry(u, res, cur, time.time() - t0)
                    e["ts"] = time.time()
                    line = json.dumps(e) + "\n"
                    with open(os.path.join(adir, "remote.jsonl"), "a") as f:
                        f.write(line)
                    remote(dest, port, f"mkdir -p {shlex.quote(a.remote_run)}/arena && "
                                       f"cat >> {shlex.quote(a.remote_run)}/arena/remote.jsonl", stdin=line)
                    print(f"update {u}: anchored Elo {res['elo']:.0f} +- {e['eval/anchored_elo_se']:.0f} "
                          f"({res['games']} games, ladder {res['ladder']})"
                          + ("; EXTRAPOLATED above the top rung" if res.get("extrapolated") else ""), flush=True)
                if a.once:
                    return 0
                continue
        except (RuntimeError, subprocess.SubprocessError, OSError) as ex:
            print(f"[{time.strftime('%H:%M:%S')}] {ex}", flush=True)
        if a.once:
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
