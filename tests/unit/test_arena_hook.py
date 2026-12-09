"""train/arena_hook.py: the trainer's background arena rating (subprocess mocked; fast, no server)."""
from __future__ import annotations

import json
import os

from arena import anchors
from train import arena_hook as H


class FakeProc:
    def __init__(self, cmd, result=None, rc=0, **kw):
        self.cmd, self.kw, self.returncode, self._done, self.result, self.rc = cmd, kw, None, False, result, rc

    def finish(self, write=True):
        jp = self.cmd[self.cmd.index("--json-out") + 1]
        if write and self.result is not None:
            with open(jp, "w") as f:
                json.dump(self.result, f)
        self._done = True

    def poll(self):
        if self._done:
            self.returncode = self.rc
        return self.returncode

    def wait(self, timeout=None):
        if not self._done:
            self.finish()
        return self.poll()


RESULT = {"player": "ckpt:run/5", "elo": 1450.0, "se": 36.0, "se_boot": 41.0, "se_used": 41.0, "clusters": 30,
          "pairing": "md_v1-n64-s0-12345678", "games": 60, "ladder": "r1-abcdef12",
          "vs": {"pikapro-mbp@0.3.0": {"games": 30, "score": 0.4}, "pokeenv-mbp@0.17.0": {"games": 30, "score": 0.6}},
          "problems": {"fallbacks": 0, "invalid": 0}, "extrapolated": False, "promotion": {"offer": False}}


def make_hook(tmp_path, every=1, check=lambda port: None, result=RESULT, rc=0):
    procs, logs, msgs = [], [], []

    def popen(cmd, **kw):
        procs.append(FakeProc(cmd, result, rc, **kw))
        return procs[-1]

    out = tmp_path / "run"
    (out / "diagnostics").mkdir(parents=True)
    hook = H.ArenaHook(str(out), every, 60, logs.append, ladder="", port=8791, python="py", popen=popen, check=check,
                       print_fn=msgs.append)
    return hook, procs, logs, msgs, out


def test_hook_launch_skip_finish_and_diag(tmp_path):
    hook, procs, logs, msgs, out = make_hook(tmp_path)
    (out / "diagnostics" / "diag_5.json").write_text(json.dumps({"update": 5, "eval": {"eval/elo": 3.0}}))
    assert hook.on_eval(5)
    cmd = procs[0].cmd
    assert cmd[:4] == ["py", "-m", "arena", "rate"] and cmd[4] == f"run:{os.path.abspath(out)}@5"
    assert "--estimate" not in cmd and procs[0].kw["env"]["JAX_PLATFORMS"] == "cpu"
    assert procs[0].kw["start_new_session"] and procs[0].kw["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert not hook.on_eval(10) and hook.skipped == [10] and len(procs) == 1      # one at a time
    assert hook.poll(11) is None and not logs                                      # still running: no blocking
    procs[0].finish()
    e = hook.poll(12)
    assert logs == [e] and e["update"] == 5 and e["eval/anchored_elo"] == 1450.0
    assert e["eval/anchored_elo_se"] == 41.0 and e["eval/anchored_ladder"] == "r1-abcdef12"
    assert e["eval/anchored_elo_se_analytic"] == 36.0 and e["eval/anchored_elo_se_boot"] == 41.0
    assert e["eval/anchored_pairs"] == 30 and e["eval/anchored_pairing"] == "md_v1-n64-s0-12345678"
    assert e["eval/anchored_vs/pikapro-mbp@0.3.0/score"] == 0.4 and e["arena/logged_at_update"] == 12
    d = json.loads((out / "diagnostics" / "diag_5.json").read_text())
    assert d["eval"]["eval/elo"] == 3.0 and d["eval"]["eval/anchored_elo"] == 1450.0 and d["arena"]["se_boot"] == 41.0
    assert hook.on_eval(15)
    assert procs[1].cmd[procs[1].cmd.index("--estimate") + 1] == "1450.0"          # previous rating as the start
    assert hook.close(16)["update"] == 15 and hook.completed == [5, 15]


def test_hook_every_and_disabled(tmp_path):
    hook, procs, logs, msgs, out = make_hook(tmp_path, every=3)
    for u in range(1, 8):
        hook.on_eval(u)
        if procs and not procs[-1]._done:
            procs[-1].finish()
    assert [p.cmd[4].rsplit("@", 1)[1] for p in procs] == ["3", "6"] and hook.completed == [3, 6]
    off, procs_off, *_ = make_hook(tmp_path / "x", every=0)
    assert not off.enabled and not off.on_eval(1) and not procs_off


def test_hook_env_missing_warns_once(tmp_path):
    hook, procs, logs, msgs, out = make_hook(tmp_path, check=lambda port: "no arena PS server")
    assert not hook.on_eval(1) and not hook.on_eval(2) and not procs
    assert len([m for m in msgs if "WARNING" in m]) == 1


def test_hook_failure_is_logged_not_raised(tmp_path):
    hook, procs, logs, msgs, out = make_hook(tmp_path, result=None, rc=1)
    assert hook.on_eval(1)
    procs[0].finish(write=False)
    assert hook.poll(2) is None and hook.failed == [1] and not logs
    assert any("failed" in m for m in msgs)
    assert hook.on_eval(3)                                        # the next eval tries again


def test_hook_real_check_without_venvs(tmp_path, monkeypatch):
    monkeypatch.setattr(anchors, "VENVS", str(tmp_path / "none"))
    assert "venv missing" in H.arena_problem(1)
