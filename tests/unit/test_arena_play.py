"""arena/play.py (python -m arena play): the glue around the policy bot. Pure helpers here; the team validation runs
PS's TeamValidator through node when the arena server tree exists; the end-to-end battle (a pikapro random bot
challenges the policy bot on the local server) is opt-in: ARENA_PLAY_E2E=1 (it compiles the policy, ~1 min, ~5 GB)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from arena import anchors, play, server


# ---------------------------------------------------------------- challenges
def test_format_is_reg_md_bo1():
    assert play.FORMAT == "gen9championsvgc2026regmd" == server.FORMAT


@pytest.mark.parametrize("fmt,active,cap,verdict", [
    ("gen9championsvgc2026regmd", 0, 4, "accept"),
    ("gen9championsvgc2026regmd", 3, 4, "accept"),
    ("gen9championsvgc2026regmd", 4, 4, "queue"),
    ("gen9championsvgc2026regmdbo3", 0, 4, "reject"),
    ("gen9championsvgc2026regmc", 0, 4, "reject"),
    ("gen9randombattle", 0, 4, "reject"),
    ("gen9championsvgc2026regmd@@@!teampreview", 0, 4, "reject"),
    (None, 0, 4, "reject"),
    ("", 0, 4, "reject"),
])
def test_challenge_verdict(fmt, active, cap, verdict):
    v, msg = play.challenge_verdict(fmt, active, cap)
    assert v == verdict
    if v == "accept":
        assert msg is None
    if v == "queue":
        assert "busy" in msg
    if v == "reject" and fmt:
        assert "Reg M-D" in msg and "\n" not in msg


# ---------------------------------------------------------------- checkpoint resolution
def test_resolve_ckpt(tmp_path):
    assert play.resolve_ckpt("random:64x2:s0") == ("random:64x2:s0", None)
    assert play.resolve_ckpt("run:/x/y@5") == ("run:/x/y@5", None)
    run = tmp_path / "myrun"
    (run / "elo").mkdir(parents=True)
    (run / "config.json").write_text("{}")
    for f in ("params_100.msgpack", "elo/params_200.msgpack", "ckpt.msgpack", "other.msgpack"):
        (run / f).write_bytes(b"")
    assert play.resolve_ckpt(str(run)) == (f"run:{run}", None)
    assert play.resolve_ckpt(str(run / "params_100.msgpack")) == (f"run:{run}@100", None)
    assert play.resolve_ckpt(str(run / "elo" / "params_200.msgpack")) == (f"run:{run}@200", None)
    assert play.resolve_ckpt(str(run / "ckpt.msgpack")) == (f"run:{run}", str(run / "ckpt.msgpack"))
    assert play.resolve_ckpt(str(run / "other.msgpack")) == (f"run:{run}", str(run / "other.msgpack"))
    with pytest.raises(FileNotFoundError):
        play.resolve_ckpt(str(tmp_path / "nope"))
    lone = tmp_path / "lone.msgpack"
    lone.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="config.json"):
        play.resolve_ckpt(str(lone))


# ---------------------------------------------------------------- teams
def _corpus(tmp_path, n=5):
    p = tmp_path / "corpus.jsonl"
    rows = [{"sheet_sha256": f"{i:02x}" * 32, "packed": f"T{i}"} for i in range(n)]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def test_team_candidates(tmp_path):
    c = _corpus(tmp_path)
    r1 = play.team_candidates("random", c, 3, seed=7)
    assert len(r1) == 3 and len({r["team"] for r in r1}) == 3
    assert r1 == play.team_candidates("random", c, 3, seed=7)          # deterministic in the seed
    assert len(play.team_candidates("random", c, 99, seed=0)) == 5
    hit = play.team_candidates("030303", c, 32, 0)
    assert [r["team"] for r in hit] == ["T3"] and hit[0]["id"] == "03" * 6
    one = tmp_path / "team.txt"
    one.write_text("Incineroar @ Sitrus Berry\nAbility: Intimidate\n- Fake Out\n")
    assert play.team_candidates(str(one), c, 32, 0)[0]["team"].startswith("Incineroar")
    pool = tmp_path / "pool.jsonl"
    pool.write_text(json.dumps({"id": "a", "packed": "P1"}) + "\n" + json.dumps({"packed": "P2"}) + "\n")
    assert [r["team"] for r in play.team_candidates(str(pool), c, 32, 0)] == ["P1", "P2"]
    with pytest.raises(ValueError):
        play.team_candidates("zzzz-not-a-team", c, 32, 0)
    with pytest.raises(ValueError):
        play.team_candidates("ffffff", c, 32, 0)                          # hex, but no such sheet


EXPORT = """Heatran (F) @ Leftovers
Ability: Flash Fire
Level: 50
EVs: 32 HP / 32 SpA / 2 SpD
Modest Nature
- Magma Storm
- Earth Power
- Substitute
- Protect

Sneasler (M) @ White Herb
Ability: Unburden
Level: 50
EVs: 21 HP / 8 Atk
Adamant Nature
- Close Combat
- Fake Out
"""


def test_team_lines():
    lines = play.team_lines(EXPORT, "Bot")
    assert lines[0] == "Bot's team this game:"
    assert lines[1] == ("Heatran (F) @ Leftovers | Flash Fire | SPs: 32 HP / 32 SpA / 2 SpD | Modest Nature | "
                        "Magma Storm / Earth Power / Substitute / Protect")
    assert lines[2].startswith("Sneasler (M) @ White Herb | Unburden | SPs: 21 HP / 8 Atk | Adamant Nature")
    assert len(lines) == 3 and all("\n" not in x for x in lines)


def _have_tree():
    return shutil.which("node") and os.path.exists(os.path.join(server.DEFAULT_TREE, "dist", "sim", "index.js"))


@pytest.mark.skipif(not _have_tree(), reason="needs node and the arena PS tree (python -m arena.server start)")
def test_validate_teams_against_reg_md():
    corpus = [json.loads(x) for _, x in zip(range(2), open(play.CORPUS))]
    rows = [{"id": "c0", "team": corpus[0]["packed"]}, {"id": "c1", "team": corpus[1]["packed"]},
            {"id": "bad", "team": "garbage"}, {"id": "export", "team": EXPORT}]
    out = play.validate_teams(rows)
    assert [r["ok"] for r in out] == [True, True, False, False]
    assert out[0]["packed"] and "Ability:" in out[0]["export"]
    assert any("6" in p for p in out[3]["problems"])                    # two mons: bring-6 rule of the format
    assert play.team_lines(out[0]["export"], "B")[1].count("|") >= 3


# ---------------------------------------------------------------- sharing, tally, server bind
def test_share_urls():
    assert play.share_urls("127.0.0.1", 8791) == [("on this Mac", "http://localhost:8791/")]
    lan = play.share_urls("0.0.0.0", 9000, ["192.168.1.5"])
    assert ("on your LAN", "http://192.168.1.5:9000/") in lan
    assert ("on your LAN", "http://10.0.0.7:8791/") in play.share_urls("10.0.0.7", 8791)


def test_local_host_for_bind():
    assert server.local_host(None) == server.local_host("0.0.0.0") == server.local_host("127.0.0.1") == "127.0.0.1"
    assert server.local_host("192.168.1.5") == "192.168.1.5"


def test_bind_config_block_appended_once(tmp_path):
    tree = tmp_path / "ps"
    (tree / "config").mkdir(parents=True)
    (tree / "pokemon-showdown").write_text("")
    (tree / "config" / "config-example.js").write_text("exports.port = 8000;\n")
    server.ensure_tree(str(tree))
    server.ensure_tree(str(tree))
    cfg = (tree / "config" / "config.js").read_text()
    assert cfg.count(server.CONFIG_MARK) == 1 and cfg.count(server.BIND_MARK) == 1
    assert cfg.index(server.CONFIG_MARK) < cfg.index(server.BIND_MARK)   # the env override comes last
    assert "process.env.ARENA_BIND" in cfg


def test_tally_summary(tmp_path):
    rows = [dict(player="ckpt:a/1", opponent="ann", won=True), dict(player="ckpt:a/1", opponent="ann", won=False),
            dict(player="ckpt:a/1", opponent="bob", won=False), dict(player="ckpt:a/1", opponent="bob", tie=True),
            dict(player="ckpt:b/2", opponent="ann", won=True)]
    s = play.tally_summary(rows, "ckpt:a/1")
    assert s["ann"] == {"w": 1, "l": 1, "t": 0, "n": 2}
    assert s["bob"] == {"w": 0, "l": 1, "t": 1, "n": 2}
    assert s["total"] == {"w": 1, "l": 2, "t": 1, "n": 4}
    assert play.tally_summary(rows)["total"]["n"] == 5
    p = tmp_path / "t.jsonl"
    assert play.load_tally(str(p)) == []
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert play.load_tally(str(p)) == rows


def test_cli_registered():
    import arena.__main__ as M
    assert "play" in open(M.__file__).read()


# ---------------------------------------------------------------- end to end (opt-in)
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("ARENA_PLAY_E2E") != "1", reason="opt-in: ARENA_PLAY_E2E=1")
def test_policy_bot_plays_one_battle_against_a_challenger(tmp_path):
    """The policy bot (random init) accepts a challenge from pikapro's random bot and finishes one battle; the tally
    gets the row."""
    port = int(os.environ.get("ARENA_PLAY_E2E_PORT", "8793"))
    pika = os.path.join(anchors.VENVS, "pikapro", "bin", "python")
    if not os.path.exists(pika):
        pytest.skip("pikapro venv missing")
    tally, logs = tmp_path / "tally.jsonl", tmp_path / "logs"
    env = {**os.environ, "ARENA_PLAY_DIR": str(tmp_path), "ARENA_MEMGUARD": os.environ.get("ARENA_MEMGUARD", "0")}
    bot = subprocess.Popen([sys.executable, "-m", "arena", "play", "--ckpt", "random:64x2:s0", "--name", "E2EBot",
                            "--port", str(port), "--tally", str(tally), "--log-dir", str(logs), "--pool-size", "4",
                            "--max-battles", "2"], cwd=server.REPO, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, start_new_session=True)
    out: list[str] = []
    try:
        t0 = time.time()
        for line in bot.stdout:
            out.append(line)
            if "is online" in line:
                break
            assert time.time() - t0 < 600, "".join(out)
        else:
            pytest.fail("bot exited before ready:\n" + "".join(out))
        teams = tmp_path / "human_teams.jsonl"
        teams.write_text(open(os.path.join(server.REPO, "arena", "teams", "md_v1.jsonl")).readline())
        human = subprocess.run([pika, "-I", os.path.join(server.REPO, "arena", "runners", "pikapro_runner.py"),
                                "--policy", "random", "--role", "challenge", "--username", "E2EHuman", "--opponent",
                                "E2EBot", "--port", str(port), "--teams", str(teams), "--games", "1"],
                               capture_output=True, text=True, timeout=300)
        games = [json.loads(x) for x in human.stdout.splitlines() if '"event": "game"' in x]
        assert len(games) == 1 and games[0]["finished"], human.stdout + human.stderr
        t0 = time.time()
        while not (tally.exists() and tally.read_text().strip()) and time.time() - t0 < 30:
            time.sleep(0.5)
        rows = play.load_tally(str(tally))
        assert len(rows) == 1, "".join(out)
        r = rows[0]
        assert r["opponent"].lower() == "e2ehuman" and r["finished"] and r["won"] == (not games[0]["won"])
        assert r["team_id"] and r["decisions"] > 0 and r["fallbacks"] == 0 and r["mask_mismatch"] == 0
    finally:
        play._stop(bot)
        server.stop(port)
