"""Play the policy yourself: a checkpoint as a bot account on the local Showdown server that accepts challenges.

    python -m arena play --ckpt runs/pilot/ppo                       # latest params_*.msgpack of the run
    python -m arena play --ckpt runs/pilot/ppo/params_5000.msgpack   # one snapshot (or .../elo/params_<u>, ckpt.msgpack)
    python -m arena play --ckpt random:64x2:s0                       # a randomly initialised policy (smoke test)
    python -m arena play --ckpt ... --team 00018963bb88              # a corpus sheet (sheet_sha256 prefix) / a team file
    python -m arena play --ckpt ... --bind 0.0.0.0                   # reachable from the LAN (see arena/README.md)

Starts (or reuses) the arena's local PS server (arena/server.py), validates the bot's teams with the server's own
TeamValidator (arena/tools/team_tool.js), and runs arena/runners/play_runner.py in the policy venv: it logs in as
``--name`` and accepts challenges in Reg M-D Bo1 (gen9championsvgc2026regmd) from anyone, at most
``--max-battles`` at once, each battle with a team drawn from the rotation. Challenges in another format are
rejected (the reason is printed here: on this --no-security server every account is unregistered, and Showdown
lets unregistered users neither PM nor chat in battles). After each battle the result and the bot's team are printed
here (to show your opponent) and a row is appended to the tally (``--tally``, JSONL). Ctrl-C stops the bot (unfinished battles are forfeited); the server
keeps running (``python -m arena.server stop``).

Stdlib only here (no JAX): the bot itself runs in arena-venvs/policy, under scripts/memguard.sh on macOS.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys

from arena import server

ARENA = os.path.dirname(os.path.abspath(__file__))
FORMAT = server.FORMAT
CORPUS = os.path.join(server.REPO, "data", "teams", "real_sheets_md_v1.jsonl")
PLAY_DIR = os.environ.get("ARENA_PLAY_DIR", os.path.join(server.WORKSPACE, "arena-play"))
DEFAULT_NAME = "VGCJaxBot"


# ---------------------------------------------------------------- checkpoint
def resolve_ckpt(ckpt: str) -> tuple[str, str | None]:
    """``--ckpt`` -> (policy spec for arena/runners/policy_runner.load_agent, explicit params file or None).

    A ``run:`` / ``random:`` spec passes through; a run directory is ``run:<dir>`` (its latest params_*.msgpack); a
    ``params_<u>.msgpack`` file is ``run:<run dir>@<u>`` (the run dir is its directory, or the one above an ``elo/``
    directory: where config.json lives); any other .msgpack file (``ckpt.msgpack``) is loaded as given."""
    if ckpt.startswith(("run:", "random:")):
        return ckpt, None
    path = os.path.abspath(ckpt)
    if os.path.isdir(path):
        return f"run:{path}", None
    if not os.path.isfile(path):
        raise FileNotFoundError(f"--ckpt {ckpt}: no such run directory or checkpoint file")
    d = os.path.dirname(path)
    run = os.path.dirname(d) if os.path.basename(d) == "elo" and not os.path.exists(os.path.join(d, "config.json")) else d
    if not os.path.exists(os.path.join(run, "config.json")):
        raise FileNotFoundError(f"--ckpt {ckpt}: no config.json in {run} (the run directory train/pilot_ppo.py wrote)")
    m = re.fullmatch(r"params_(\d+)\.msgpack", os.path.basename(path))
    if m and os.path.dirname(path) in (run, os.path.join(run, "elo")):
        return f"run:{run}@{m.group(1)}", None
    return f"run:{run}", path


# ---------------------------------------------------------------- challenges
def challenge_verdict(fmt: str | None, active: int, max_battles: int) -> tuple[str, str | None]:
    """What the bot does with a new challenge in format ``fmt`` (Showdown format id, custom rules after ``@@@``) while
    ``active`` battles run: ("accept", None), ("queue", message: accepted when a table frees up) or
    ("reject", message)."""
    if not fmt:
        return "reject", None
    base, _, rules = fmt.partition("@@@")
    if base != FORMAT:
        return "reject", (f"I only play [Gen 9 Champions] VGC 2026 Reg M-D (Bo1, format {FORMAT}); "
                          f"challenge me again in that format.")
    if rules:
        return "reject", "No custom rules, please: challenge me in plain Reg M-D (Bo1)."
    if active >= max_battles:
        return "queue", (f"All {max_battles} of my tables are busy; your challenge stays open and I accept it as soon "
                         "as a battle ends.")
    return "accept", None


# ---------------------------------------------------------------- teams
def team_lines(export: str, name: str) -> list[str]:
    """A Showdown export as one-line messages: a header, then one line per Pokémon
    (``Species @ Item | Ability | Nature | SPs: ... | Move / Move / ...``)."""
    out = [f"{name}'s team this game:"]
    for block in re.split(r"\n\s*\n", export.strip()):
        rows = [r.strip() for r in block.splitlines() if r.strip()]
        if not rows:
            continue
        head, rest = rows[0], rows[1:]
        moves = [r[1:].strip() for r in rest if r.startswith("-")]
        bits = [head]
        for r in rest:
            if r.startswith("Ability:"):
                bits.append(r[len("Ability:"):].strip())
            elif r.endswith("Nature"):
                bits.append(r)
            elif r.startswith("EVs:"):
                bits.append("SPs: " + r[len("EVs:"):].strip())
        bits.append(" / ".join(moves))
        out.append(" | ".join(b for b in bits if b))
    return out


def load_corpus(path: str = CORPUS) -> list[dict]:
    rows = []
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            sha = r.get("sheet_sha256", "")
            rows.append({"id": sha[:12] or str(len(rows)), "sha": sha, "team": r["packed"]})
    return rows


def team_candidates(team: str, corpus_path: str, pool_size: int, seed: int) -> list[dict]:
    """``--team`` -> candidate rows {"id", "team"} (validated afterwards):

    * ``random``: ``pool_size`` distinct corpus sheets drawn with ``seed`` (each battle picks one of the valid ones);
    * a file: a JSONL pool (rows with "packed", optional "id"), else one team as packed text or a Showdown export;
    * else a corpus sheet_sha256 prefix (at least 6 hex)."""
    if team == "random":
        rows = load_corpus(corpus_path)
        return random.Random(seed).sample(rows, min(pool_size, len(rows)))
    if os.path.isfile(team):
        text = open(team).read()
        if team.endswith(".jsonl"):
            out = []
            for i, line in enumerate(text.splitlines()):
                if line.strip():
                    r = json.loads(line)
                    out.append({"id": str(r.get("id") or r.get("sheet_sha256", "")[:12] or i), "team": r["packed"]})
            return out
        return [{"id": os.path.basename(team), "team": text}]
    if re.fullmatch(r"[0-9a-f]{6,64}", team):
        hits = [r for r in load_corpus(corpus_path) if r["sha"].startswith(team)]
        if hits:
            return hits[:1]
    raise ValueError(f"--team {team!r}: 'random', a team / pool file, or a sheet_sha256 prefix of {corpus_path}")


def validate_teams(rows: list[dict], tree: str = server.DEFAULT_TREE, fmt: str = FORMAT) -> list[dict]:
    """Each row + {"ok", "problems", "packed", "export"} from PS's TeamValidator for ``fmt`` (the server's tree)."""
    inp = "".join(json.dumps({"team": r["team"]}) + "\n" for r in rows)
    p = subprocess.run(["node", os.path.join(ARENA, "tools", "team_tool.js"), "--format", fmt], input=inp,
                       capture_output=True, text=True, env={**os.environ, "PS_ROOT": tree}, cwd=server.REPO)
    if p.returncode != 0:
        raise RuntimeError(f"team validation failed: {p.stderr.strip()[-2000:]}")
    res = [json.loads(x) for x in p.stdout.splitlines() if x.strip()]
    return [{**r, **v} for r, v in zip(rows, res)]


# ---------------------------------------------------------------- sharing
def share_urls(bind: str, port: int, lan_ips: list[str] | None = None) -> list[tuple[str, str]]:
    """(who, URL) pairs to print. The server's index page sends the browser to the Showdown web client for this
    server (see arena/README.md, "Play the policy")."""
    out = [("on this Mac", f"http://localhost:{port}/")]
    if bind in ("0.0.0.0", "::"):
        out += [("on your LAN", f"http://{ip}:{port}/") for ip in (lan_ips or [])]
    elif server.local_host(bind) != "127.0.0.1":
        out.append(("on your LAN", f"http://{bind}:{port}/"))
    return out


def lan_ips() -> list[str]:
    """This machine's non-loopback IPv4 addresses (best effort, stdlib only; nothing is sent anywhere)."""
    import socket
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))   # UDP connect sends no packet: it only picks the outgoing interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


# ---------------------------------------------------------------- tally
def tally_summary(rows: list[dict], player: str | None = None) -> dict:
    """Per opponent: {"w", "l", "t", "n"} over the tally rows (of ``player`` only, if given), plus "total"."""
    out: dict[str, dict] = {}
    for r in rows:
        if player and r.get("player") != player:
            continue
        for k in (r.get("opponent") or "?", "total"):
            s = out.setdefault(k, {"w": 0, "l": 0, "t": 0, "n": 0})
            s["n"] += 1
            if r.get("tie"):
                s["t"] += 1
            elif r.get("won") is True:
                s["w"] += 1
            elif r.get("won") is False:
                s["l"] += 1
    return out


def load_tally(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    return [json.loads(x) for x in open(path) if x.strip()]


# ---------------------------------------------------------------- main
def _descendants(pid: int) -> list[int]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    kids: dict[int, list[int]] = {}
    for line in out.splitlines():
        c, pp = (int(x) for x in line.split())
        kids.setdefault(pp, []).append(c)
    todo, seen = [pid], []
    while todo:
        for c in kids.get(todo.pop(), []):
            seen.append(c)
            todo.append(c)
    return seen


def _stop(p: subprocess.Popen) -> None:
    """SIGINT to the bot (memguard runs it in its own process group, so every descendant is signalled), which
    forfeits its unfinished battles and logs out; SIGKILL after 20 s."""
    if p.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, 20), (signal.SIGKILL, 5)):
        for pid in _descendants(p.pid) + [p.pid]:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        try:
            p.wait(wait)
            return
        except subprocess.TimeoutExpired:
            pass


def runner_cmd(spec: str, params: str | None, name: str, port: int, host: str, teams_file: str, max_battles: int,
               tally: str, log_dir: str, seed: int, greedy: bool, timer: bool) -> list[str]:
    from arena import anchors
    py = os.path.join(anchors.VENVS, "policy", "bin", "python")
    if not os.path.exists(py):
        raise FileNotFoundError(f"{py} missing: set up the policy venv (arena/README.md, Setup)")
    cmd = [py, "-I", os.path.join(ARENA, "runners", "play_runner.py"), "--policy", spec, "--username", name,
           "--port", str(port), "--host", host, "--teams", teams_file, "--max-battles", str(max_battles),
           "--tally", tally, "--log-dir", log_dir, "--seed", str(seed)]
    if params:
        cmd += ["--params", params]
    if greedy:
        cmd.append("--greedy")
    if not timer:
        cmd.append("--no-timer")
    if anchors._memguard():
        cmd = ["env", f"MEM_CAP_GB={os.environ.get('ARENA_MEM_CAP_GB', '10')}", "bash",
               os.path.join(server.REPO, "scripts", "memguard.sh")] + cmd
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arena play", description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="run dir, params_<u>.msgpack / ckpt.msgpack file, run:<dir>[@u] or "
                                                  "random:<d>x<depth>[:s<seed>]")
    ap.add_argument("--team", default="random", help="'random' (corpus rotation), a team / JSONL pool file, or a "
                                                     "corpus sheet_sha256 prefix")
    ap.add_argument("--corpus", default=CORPUS, help="the M-D sheet corpus for --team random / prefixes")
    ap.add_argument("--pool-size", type=int, default=32, help="--team random: corpus sheets in the rotation")
    ap.add_argument("--name", default=DEFAULT_NAME, help="the bot's account name on the server")
    ap.add_argument("--port", type=int, default=server.DEFAULT_PORT)
    ap.add_argument("--bind", default=None, help="server listen address when it is started here (default 127.0.0.1; "
                                                 "0.0.0.0 for the LAN). A running server keeps its own")
    ap.add_argument("--max-battles", type=int, default=4, help="battles at once (further challenges wait)")
    ap.add_argument("--tally", default=os.path.join(PLAY_DIR, "tally.jsonl"), help="win/loss log (JSONL)")
    ap.add_argument("--log-dir", default=os.path.join(PLAY_DIR, "logs"), help="battle logs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true", help="argmax actions (default: sample, as in training)")
    ap.add_argument("--no-timer", dest="timer", action="store_false", help="do not turn the battle timer on")
    ap.add_argument("--tree", default=server.DEFAULT_TREE)
    a = ap.parse_args(argv)
    if a.max_battles < 1:
        ap.error("--max-battles must be at least 1")

    spec, params = resolve_ckpt(a.ckpt)
    server.ensure_tree(a.tree)
    rows = validate_teams(team_candidates(a.team, a.corpus, a.pool_size, a.seed), a.tree)
    good = [r for r in rows if r["ok"]]
    for r in rows:
        if not r["ok"]:
            print(f"[play] team {r['id']} is not legal in {FORMAT}: {'; '.join(r['problems'][:3])}", file=sys.stderr)
    if not good:
        print("[play] no legal team for the bot", file=sys.stderr)
        return 2
    print(f"[play] {len(good)} / {len(rows)} teams legal in {FORMAT}", flush=True)

    try:
        pid = server.start(a.port, a.tree, bind=a.bind)
    except (RuntimeError, TimeoutError) as e:
        print(f"[play] {e}", file=sys.stderr)
        return 2
    bind = server.running_bind(a.port, a.tree)
    host = server.local_host(bind)
    print(f"[play] PS server pid {pid} on {bind}:{a.port}", flush=True)

    os.makedirs(PLAY_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.tally)) or ".", exist_ok=True)
    os.makedirs(a.log_dir, exist_ok=True)
    teams_file = os.path.join(PLAY_DIR, f"teams-{a.name}-{a.port}.jsonl")
    with open(teams_file, "w") as f:
        for r in good:
            f.write(json.dumps({"id": r["id"], "packed": r["packed"], "export": r["export"]}) + "\n")

    cmd = runner_cmd(spec, params, a.name, a.port, host, teams_file, a.max_battles, a.tally, a.log_dir, a.seed,
                     a.greedy, a.timer)
    print(f"[play] loading {spec}{' (' + params + ')' if params else ''} (the first start compiles the policy: "
          "about 30-60 s)", flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, start_new_session=True)
    try:
        for line in p.stdout:
            try:
                ev = json.loads(line)
            except ValueError:
                print(line, end="", flush=True)
                continue
            if ev.get("event") == "ready":
                print(f"\n[play] {a.name} is online as {ev.get('player')} ({ev.get('n_params')} params, belief "
                      f"{ev.get('belief')}); accepting {FORMAT} challenges, {a.max_battles} at once.")
                print("[play] open the Showdown client:")
                for who, url in share_urls(bind, a.port, lan_ips()):
                    print(f"         {who:<12} {url}")
                print(f"[play] pick a name, build a Reg M-D team in the Teambuilder, then find user '{a.name}' and "
                      f"challenge it in '[Gen 9 Champions] VGC 2026 Reg M-D'. Ctrl-C stops the bot.\n", flush=True)
            elif ev.get("event") == "game":
                s = tally_summary(load_tally(a.tally), ev.get("player")).get(ev.get("opponent") or "?", {})
                res = "tie" if ev.get("tie") else {True: "won", False: "lost"}.get(ev.get("won"), "no result")
                print(f"[play] {ev.get('room')}: bot {res} vs {ev.get('opponent')} in {ev.get('turns')} turns "
                      f"(team {ev.get('team_id')}); vs them so far: {s.get('w', 0)}-{s.get('l', 0)}"
                      + (f"-{s['t']}" if s.get("t") else ""), flush=True)
                row = next((r for r in good if r["id"] == ev.get("team_id")), None)
                if row:
                    print("\n".join("         " + x for x in team_lines(row["export"], a.name)), flush=True)
            elif ev.get("event") == "challenge":
                print(f"[play] challenge from {ev.get('from')} in {ev.get('format')}: {ev.get('verdict')}"
                      + (f" ({ev['why']})" if ev.get("why") else ""), flush=True)
            else:
                print(f"[play] {json.dumps(ev)}", flush=True)
    except KeyboardInterrupt:
        print("\n[play] stopping the bot (unfinished battles are forfeited)", flush=True)
    finally:
        _stop(p)
    rc = p.wait()
    tot = tally_summary(load_tally(a.tally)).get("total")
    if tot:
        print(f"[play] tally {a.tally}: bot {tot['w']}-{tot['l']}" + (f"-{tot['t']}" if tot["t"] else "")
              + f" over {tot['n']} games", flush=True)
    if rc not in (0, 130, -signal.SIGINT):
        print(f"[play] bot exited with {rc} (memguard kill? see its stderr above)", file=sys.stderr)
    return 0 if rc in (0, 130, -signal.SIGINT) else 1


if __name__ == "__main__":
    sys.exit(main())
