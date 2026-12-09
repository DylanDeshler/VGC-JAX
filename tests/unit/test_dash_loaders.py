"""train/dash/loaders.py: JSONL tailing by byte offset, session segmentation / resume dedupe, Elo loading (no JAX)."""
import json
import math

from train.dash import loaders as L


def _write(path, recs, mode="w", tail=""):
    with open(path, mode) as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
        f.write(tail)


def _m(u, session="s1", ts=None, **kw):
    return dict(update=u, session=session, ts=float(u) if ts is None else ts, pg_loss=0.0, v_loss=1.0, **kw)


def test_read_from_offset_partial_line_and_reset(tmp_path):
    p = tmp_path / "train_log.jsonl"
    _write(p, [_m(1), _m(2)], tail='{"update": 3, "pg_lo')
    recs, off, reset = L.read_jsonl_from(p, 0)
    assert [r["update"] for _, r in recs] == [1, 2] and not reset
    assert off == len(p.read_bytes()) - len('{"update": 3, "pg_lo')   # partial line left for later
    assert recs[1][0] == len(json.dumps(_m(1))) + 1                   # start byte of line 2
    with open(p, "a") as f:
        f.write('ss": 0.0}\n')
    recs2, off2, _ = L.read_jsonl_from(p, off)
    assert [r["update"] for _, r in recs2] == [3] and recs2[0][0] == off and off2 == len(p.read_bytes())
    _write(p, [_m(9)])                                                # rewritten shorter: restart at 0
    recs3, _, reset3 = L.read_jsonl_from(p, off2)
    assert reset3 and [r["update"] for _, r in recs3] == [9]


def test_nan_and_garbage_lines(tmp_path):
    p = tmp_path / "train_log.jsonl"
    p.write_text('{"update": 1, "x": NaN}\nnot json\n[1, 2]\n{"update": 2}\n')
    recs, _, _ = L.read_jsonl_from(p, 0)
    assert [r["update"] for _, r in recs] == [1, 2] and math.isnan(recs[0][1]["x"])
    assert L.sanitize(recs[0][1]) == {"update": 1, "x": None}


def test_segmentation_by_session_and_backwards_update():
    recs = [_m(1), _m(2), _m(3), _m(4, session="s2"), _m(5, session="s2")]
    idx, segs = L.segment(recs)
    assert idx == [0, 0, 0, 1, 1] and [s.first_update for s in segs] == [1, 4]
    assert L.dedupe(recs, idx, segs) == recs                          # no overlap: nothing dropped
    old = [{k: v for k, v in r.items() if k != "session"} for r in [_m(1), _m(2), _m(3), _m(2), _m(3), _m(4)]]
    idx, segs = L.segment(old)                                        # legacy logs: update going backwards
    assert idx == [0, 0, 0, 1, 1, 1]


def test_resume_overlap_later_session_wins():
    # crash after the checkpoint at 2: session 1 logged 1..4, session 2 resumed from 2 and replays 3, 4, then 5
    recs = [_m(1), _m(2), _m(3, a=1), _m(4, a=1), _m(3, session="s2", a=2), _m(4, session="s2", a=2),
            _m(5, session="s2", a=2)]
    idx, segs = L.segment(recs)
    assert segs[0].cutoff == 3 and math.isinf(segs[1].cutoff)
    kept = L.dedupe(recs, idx, segs)
    assert [(r["update"], r.get("a")) for r in kept] == [(1, None), (2, None), (3, 2), (4, 2), (5, 2)]
    # a third session overlapping both earlier ones cuts both
    recs3 = recs + [_m(2, session="s3", a=3)]
    idx3, segs3 = L.segment(recs3)
    assert [s.cutoff for s in segs3[:2]] == [2, 2]
    assert [(r["update"], r.get("a")) for r in L.dedupe(recs3, idx3, segs3)] == [(1, None), (2, 3)]


def test_eval_lines_share_update_without_new_segment():
    recs = [_m(10), {"update": 10, "session": "s1", "ts": 10.5, "eval/elo": 5.0}, _m(11)]
    idx, segs = L.segment(recs)
    assert idx == [0, 0, 0] and len(segs) == 1
    assert L.is_metric(recs[0]) and not L.is_eval(recs[0]) and L.is_eval(recs[1]) and not L.is_metric(recs[1])


def test_runlog_incremental_tail(tmp_path):
    p = tmp_path / "train_log.jsonl"
    _write(p, [_m(1), _m(2)])
    lg = L.RunLog(str(tmp_path))
    lg.refresh()
    off = lg.next_offset
    _write(p, [_m(2, session="s2"), _m(3, session="s2")], mode="a")
    lg.refresh()
    assert len(lg.records) == 4 and lg.seg_idx == [0, 0, 1, 1]
    new, reset = lg.since(off)
    assert not reset and [(r["update"], r["_seg"]) for r in new] == [(2, 1), (3, 1)]
    allr, _ = lg.since(0)
    assert len(allr) == 4
    _, reset = lg.since(10 ** 9)                                      # offset past the end: the client must reset
    assert reset
    m, e = lg.split()
    assert [r["update"] for r in m] == [1, 2, 3] and m[1]["session"] == "s2" and e == []
    _write(p, [_m(7, session="s9")])                                  # truncated / rewritten log
    assert lg.refresh() and [r["update"] for r in lg.records] == [7]


def test_ema_debiased_and_skips_missing():
    assert L.ema([1.0, 1.0, 1.0], 0.9) == [1.0, 1.0, 1.0]
    out = L.ema([None, 2.0, float("nan"), 4.0], 0.5)
    assert out[0] is None and out[1] == 2.0 and out[2] == 2.0 and abs(out[3] - (0.25 * 2 + 0.5 * 4) / 0.75) < 1e-12
    assert L.ema([0.0, 10.0], 0.0) == [0.0, 10.0]


def test_load_elo_and_find_runs(tmp_path):
    run = tmp_path / "a" / "b" / "run1"
    (run / "elo").mkdir(parents=True)
    (run / "train_log.jsonl").write_text("")
    (run / "elo" / "ratings.json").write_text(json.dumps({"random": 0.0, "heuristic": 50.0, "u20": 120.0,
                                                          "u10": 80.0}))
    (run / "elo" / "ratings_se.json").write_text(json.dumps({"random": 0.0, "heuristic": 30.0, "u20": 40.0,
                                                             "u10": 35.0}))
    _write(run / "elo" / "games.jsonl", [dict(a="u10", b="random", wins=20, draws=2, games=32),
                                         dict(a="u20", b="random", wins=25, draws=0, games=32),
                                         dict(a="u20", b="u10", wins=18, draws=0, games=32)])
    e = L.load_elo(str(run))
    assert [c["update"] for c in e["curve"]] == [10, 20] and e["curve"][1] == dict(update=20, elo=120.0, se=40.0)
    assert e["bots"]["heuristic"] == dict(elo=50.0, se=30.0)
    assert e["games"]["total_games"] == 96 and e["games"]["per_player"]["u20"] == 64
    (tmp_path / "other").mkdir()
    assert L.find_runs(str(tmp_path)) == [str(run)]
    assert L.load_elo(str(tmp_path / "other"))["curve"] == []


# ---------------------------------------------------------------------------------------------------- P2 loaders
def test_wilson():
    lo, hi = L.wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3          # textbook value for 50 / 100
    lo, hi = L.wilson(0, 10)
    assert lo == 0.0 and 0.27 < hi < 0.28
    lo, hi = L.wilson(10, 10)
    assert hi == 1.0 and 0.72 < lo < 0.73
    assert L.wilson(3, 0) == (None, None)


def test_head_to_head_and_matrix():
    games = [dict(a="u20", b="u10", wins=6, draws=2, games=10), dict(a="u20", b="random", wins=9, draws=0, games=10),
             dict(a="u30", b="u20", wins=3, draws=0, games=10), dict(a="u20", b="u10", wins=4, draws=0, games=10)]
    acc = L.head_to_head(games)
    c = acc[("u20", "u10")]
    assert c["games"] == 20 and c["wins"] == 10 and c["draws"] == 2 and abs(c["score"] - 0.55) < 1e-12
    r = acc[("u10", "u20")]
    assert r["wins"] == 8 and abs(r["score"] - 0.45) < 1e-12           # complement
    m = L.h2h_matrix(games, {"random": 0.0, "u10": 100.0, "u20": 100.0, "u30": 0.0})
    assert m["players"] == ["random", "u10", "u20", "u30"]
    assert len(m["cells"]) == 6 and len(m["points"]) == 3
    p = next(x for x in m["points"] if x["a"] == "u20" and x["b"] == "u10")
    assert abs(p["expected"] - 0.5) < 1e-12 and abs(p["observed"] - 0.55) < 1e-12 and p["lo"] < 0.55 < p["hi"]
    q = next(x for x in m["points"] if x["a"] == "u30")
    assert abs(q["expected"] - 1 / (1 + 10 ** (100 / 400))) < 1e-12


def test_pfsp_derivation_and_summary():
    p = L.pfsp_probs([5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0, 10, -1], "pfsp", 1.0)
    w0, w1 = 1 - 6 / 8, 1 - 1 / 2                                       # 1 - (wins + 1) / (games + 2)
    assert abs(p[0] - w0 / (w0 + w1)) < 1e-12 and p[2] == 0.0
    assert L.pfsp_probs([1.0, 2.0], [3.0, 3.0], [0, 5], "uniform") == [0.5, 0.5]
    assert L.pfsp_probs([0.0], [0.0], [-1]) == [0.0]
    d = dict(update=20, elo={"u20": 5.0}, league=dict(hof_update=[0, 10, -1], hof_wins=[5.0, 0.0, 0.0],
                                                      hof_games=[6.0, 0.0, 0.0]),
             usage=dict(episodes=3, species=[dict(name="a", brought=1), dict(name="b", brought=5)], lead_pairs=[]))
    s = L.summarize_diag(d, dict(league_sampling="pfsp", pfsp_power=1.0))
    lg = s["league"]
    assert lg["pfsp_derived"] and lg["n_filled"] == 2 and abs(sum(lg["pfsp_p"]) - 1) < 1e-12
    assert abs(lg["pfsp_entropy"] - L.entropy(lg["pfsp_p"])) < 1e-12
    assert lg["hof_winrate"][0] == 5 / 6 and lg["hof_winrate"][1] is None
    assert [x["name"] for x in s["usage"]["species"]] == ["b", "a"] and "lead_pairs" not in s["usage"]
    logged = L.summarize_diag(dict(d, league=dict(d["league"], pfsp_p=[0.9, 0.1, 0.0])))
    assert logged["league"]["pfsp_p"] == [0.9, 0.1, 0.0] and "pfsp_derived" not in logged["league"]
    old = L.summarize_diag(dict(update=5))                              # pre-P2 diag: nothing to derive
    assert old["usage"] is None and old["league"] == {}


def test_diag_cache(tmp_path):
    (tmp_path / "diagnostics").mkdir()
    p = tmp_path / "diagnostics" / "diag_10.json"
    p.write_text(json.dumps(dict(update=10, elo={"u10": 1.0})))
    (tmp_path / "diagnostics" / "diag_x.json").write_text("{}")
    c = L.DiagCache()
    s = c.summaries(str(tmp_path))
    assert [x["update"] for x in s] == [10] and s[0]["elo"] == {"u10": 1.0}
    assert c.summaries(str(tmp_path))[0] is s[0]                         # cached


def test_eval_table():
    ev = [{"update": 10, "eval/elo": 5.0, "eval/random/win": 0.5, "eval/random/score": 0.5, "eval/random/n": 100.0,
           "eval/random/finished": 1.0},
          {"update": 20, "eval/u10/win": 0.25, "eval/u10/score": 0.3}]          # pre-P0 line: no n
    t = L.eval_table(ev)
    assert [(r["update"], r["opp"]) for r in t] == [(10, "random"), (20, "u10")]
    assert abs(t[0]["win_lo"] - 0.4038) < 1e-3 and t[0]["finished"] == 1.0
    assert t[1]["n"] is None and t[1]["win_lo"] is None and t[1]["score"] == 0.3
