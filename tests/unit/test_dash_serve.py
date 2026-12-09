"""train/dash/serve.py: the JSON API over a synthetic run dir, on an ephemeral localhost port (no JAX)."""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from train.dash import serve as S


def _line(u, session, **kw):
    return json.dumps(dict(update=u, session=session, ts=time.time() - 100 + u, pg_loss=0.0, v_loss=1.0,
                           approx_kl=0.01, **kw)) + "\n"


@pytest.fixture()
def server(tmp_path):
    run = tmp_path / "grp" / "r1"
    (run / "elo").mkdir(parents=True)
    with open(run / "train_log.jsonl", "w") as f:
        f.writelines([_line(1, "a"), _line(2, "a"), _line(3, "a", x=float("nan")), _line(3, "b"), _line(4, "b")])
        f.write(json.dumps({"update": 4, "session": "b", "ts": time.time(), "eval/elo": 9.0}) + "\n")
    (run / "heartbeat.json").write_text(json.dumps(dict(update=4, ts=time.time(), phase="train")))
    (run / "config.json").write_text(json.dumps(dict(target_kl=0.02, total_updates=10)))
    (run / "elo" / "ratings.json").write_text(json.dumps({"random": 0.0, "heuristic": 40.0, "u4": 70.0}))
    (run / "elo" / "ratings_se.json").write_text(json.dumps({"random": 0.0, "heuristic": 20.0, "u4": 30.0}))
    S.Handler.store = S.Store(str(tmp_path))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", run
    srv.shutdown()
    srv.server_close()


def _get(base, path):
    with urllib.request.urlopen(base + path) as r:
        return json.loads(r.read())


def _code(base, path):
    try:
        with urllib.request.urlopen(base + path) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_api(server):
    base, run = server
    runs = _get(base, "/api/runs")["runs"]
    assert [r["id"] for r in runs] == ["grp/r1"]
    r = runs[0]
    assert r["status"]["status"] == "live" and r["update"] == 4 and r["elo"] == 70.0 and r["n_sessions"] == 2
    log = _get(base, "/api/log?run=grp/r1&offset=0")
    assert len(log["records"]) == 6 and log["records"][2]["x"] is None            # NaN -> null
    assert [s["cutoff"] for s in log["segments"]] == [3, None]
    with open(run / "train_log.jsonl", "a") as f:
        f.write(_line(5, "b"))
    tail = _get(base, f"/api/log?run=grp/r1&offset={log['next_offset']}")
    assert [x["update"] for x in tail["records"]] == [5] and not tail["reset"]
    elo = _get(base, "/api/elo?run=grp/r1")
    assert elo["curve"] == [dict(update=4, elo=70.0, se=30.0)] and elo["bots"]["heuristic"]["elo"] == 40.0
    meta = _get(base, "/api/run?run=grp/r1")
    assert meta["config"]["target_kl"] == 0.02 and "thresholds" in meta
    assert _get(base, "/api/alerts?run=grp/r1")["status"]["status"] == "live"
    assert _get(base, "/api/diags?run=grp/r1") == {"diags": [], "evals": []}
    (run / "diagnostics").mkdir()
    (run / "diagnostics" / "diag_4.json").write_text(json.dumps(dict(
        update=4, elo={"u4": 70.0}, league=dict(hof_update=[0, -1], hof_wins=[1.0, 0.0], hof_games=[2.0, 0.0]))))
    d = _get(base, "/api/diags?run=grp/r1")["diags"]
    assert [x["update"] for x in d] == [4] and d[0]["league"]["pfsp_p"] == [1.0, 0.0] and d[0]["league"]["pfsp_derived"]
    assert _get(base, "/api/diag?run=grp/r1&update=4")["update"] == 4


def test_errors_and_static_confinement(server):
    base, _ = server
    assert _code(base, "/api/log?run=nope") == 404
    assert _code(base, "/api/log?run=grp/r1&offset=x") == 400
    assert _code(base, "/api/diag?run=grp/r1&update=3") == 404
    assert _code(base, "/index.html") == 200
    assert _code(base, "/../serve.py") == 404 and _code(base, "/%2e%2e/serve.py") == 404
