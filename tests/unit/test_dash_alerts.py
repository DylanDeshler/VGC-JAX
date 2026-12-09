"""train/dash/alerts.py: run status from the heartbeat and the core alert rules on synthetic series (no JAX)."""
from train.dash import alerts as A

NOW = 1_000_000.0
CFG = dict(target_kl=0.02)


def _metrics(n, **over):
    """n healthy metric lines, one per 10 s ending at NOW; `over` maps key -> value or f(i)."""
    out = []
    for i in range(n):
        r = dict(update=i + 1, ts=NOW - 10.0 * (n - 1 - i), pg_loss=0.0, v_loss=0.5, approx_kl=0.01,
                 epochs_used=1.0, clipfrac=0.1, entropy=1.0, explained_var=0.6, grad_norm=1.0, battles_per_sec=100.0,
                 **{"nonfinite/value": 0.0, "err/turn_cap": 3.0, "err/illegal_action": 0.0,
                    "host/mem_available_gb": 50.0, "host/mem_total_gb": 100.0})
        for k, v in over.items():
            r[k] = v(i) if callable(v) else v
        out.append(r)
    return out


def ids(alerts):
    return {a.id for a in alerts}


def test_healthy_run_has_no_alerts():
    m = _metrics(60)
    st = A.run_status(m, [], dict(update=60, ts=NOW - 5, phase="train"), NOW)
    assert st["status"] == "live"
    assert A.evaluate(m, [], CFG, st) == []


def test_status_phases():
    m = _metrics(30)
    hb = lambda phase, age: dict(update=30, ts=NOW - age, phase=phase)  # noqa: E731
    assert A.run_status(m, [], hb("done", 9999), NOW)["status"] == "finished"
    assert A.run_status(m, [], hb("compiling", 600), NOW)["status"] == "compiling"
    assert A.run_status(m, [], hb("compiling", 50 * 60), NOW)["status"] == "stalled"
    ev = [dict(update=10, eval_seconds=400.0, **{"eval/elo": 1.0})]
    assert A.run_status(m, ev, hb("eval", 1000), NOW)["status"] == "evaluating"     # < 3 x 400 s
    assert A.run_status(m, ev, hb("eval", 1300), NOW)["status"] == "stalled"
    assert A.run_status(m, [], hb("train", 599), NOW)["status"] == "live"          # max(10 min, 5 x 10 s)
    assert A.run_status(m, [], hb("train", 700), NOW)["status"] == "stalled"
    assert A.run_status(m, [], hb("train", 4000), NOW)["status"] == "crashed"
    assert A.run_status(m, [], None, NOW)["status"] == "live"                      # legacy: log age only
    assert A.run_status(m, [], None, NOW + 5000)["status"] == "crashed"
    st = A.run_status(m, [], hb("train", 700), NOW)
    assert "stalled" in ids(A.evaluate(m, [], CFG, st))


def test_nonfinite_and_engine_errors_ignore_turn_cap():
    m = _metrics(30, **{"err/turn_cap": 50.0})
    assert A.rule_engine_errors(m, A.THRESHOLDS) == []
    m[-1]["err/illegal_action"] = 2.0
    a = A.rule_engine_errors(m, A.THRESHOLDS)
    assert a and a[0].level == "red" and "illegal_action" in a[0].detail and "turn_cap" not in a[0].detail
    m[-2]["nonfinite/value"] = 4.0
    m[-1]["skipped_nonfinite_grad"] = 1.0
    a = A.rule_nonfinite(m, A.THRESHOLDS)
    assert a and a[0].level == "red" and a[0].update == 30 and "2 of the last 10" in a[0].detail
    m2 = _metrics(30, **{"gpu/bytes_limit": float("nan")})                         # unavailable gpu stats: not an alert
    m2[-1]["v_loss"] = float("nan")
    assert "v_loss" in A.rule_nonfinite(m2, A.THRESHOLDS)[0].detail


def test_kl_rules():
    m = _metrics(30, approx_kl=lambda i: 0.05 if i in (25, 27, 29) else 0.01)
    assert "kl_spike" in ids(A.evaluate(m, [], CFG, {}))
    m = _metrics(30, approx_kl=lambda i: 0.05 if i in (27, 29) else 0.01)
    assert "kl_spike" not in ids(A.evaluate(m, [], CFG, {}))
    assert "kl_spike" not in ids(A.evaluate(_metrics(30, approx_kl=1.0), [], dict(target_kl=0), {}))
    m = _metrics(30, epochs_used=lambda i: 0.2 if i >= 20 else 1.0)
    assert "kl_limited" in ids(A.evaluate(m, [], CFG, {}))
    m[-1]["epochs_used"] = 0.5
    assert "kl_limited" not in ids(A.evaluate(m, [], CFG, {}))


def test_clip_entropy_grad():
    assert "clip" in ids(A.evaluate(_metrics(30, clipfrac=lambda i: 0.4 if i >= 18 else 0.1), [], CFG, {}))
    assert "entropy_collapse" in ids(A.evaluate(_metrics(40, entropy=lambda i: 2.0 if i < 10 else 0.3), [], CFG, {}))
    assert "entropy_collapse" not in ids(A.evaluate(_metrics(40, entropy=lambda i: 2.0 - i * 0.02), [], CFG, {}))
    g = _metrics(50)
    g[-1]["grad_norm"] = 6.0
    assert "grad_spike" in ids(A.evaluate(g, [], CFG, {}))
    g[-1]["grad_norm"] = 4.0
    assert "grad_spike" not in ids(A.evaluate(g, [], CFG, {}))


def test_explained_variance():
    th = A.THRESHOLDS
    early = _metrics(50, explained_var=0.1)
    assert A.rule_explained_var(early, th) == []                                    # < ev_after updates
    late = _metrics(600, explained_var=0.1)
    assert A.rule_explained_var(late, th)[0].level == "amber"
    neg = _metrics(600, explained_var=-0.2)
    assert A.rule_explained_var(neg, th)[0].level == "red"
    drop = _metrics(100, explained_var=lambda i: 0.9 if i < 80 else 0.5)
    a = A.rule_explained_var(drop, th)
    assert a and a[0].id == "explained_var_drop"


def test_throughput_and_memory():
    m = _metrics(60, battles_per_sec=lambda i: 100.0 if i < 55 else 50.0)
    assert "throughput" in ids(A.evaluate(m, [], CFG, {}))
    assert "throughput" not in ids(A.evaluate(_metrics(60, battles_per_sec=lambda i: 100.0 if i < 55 else 80.0),
                                              [], CFG, {}))
    g = _metrics(20, **{"gpu/peak_bytes_in_use": 44.0, "gpu/bytes_limit": 46.0})
    assert "gpu_memory" in ids(A.evaluate(g, [], CFG, {}))
    h = _metrics(20, **{"host/mem_available_gb": 10.0})
    assert [a.level for a in A.evaluate(h, [], CFG, {}) if a.id == "host_memory"] == ["amber"]
    h = _metrics(20, **{"host/mem_available_gb": 5.0})
    assert [a.level for a in A.evaluate(h, [], CFG, {}) if a.id == "host_memory"] == ["red"]
    small = _metrics(20, **{"host/mem_available_gb": 1.5, "host/mem_total_gb": 8.0})  # < 2 GB available
    assert [a.level for a in A.evaluate(small, [], CFG, {}) if a.id == "host_memory"] == ["red"]
    # the latest line by time wins, eval lines included
    ev = [dict(update=20, ts=NOW + 1, **{"eval/elo": 0.0, "host/mem_available_gb": 3.0, "host/mem_total_gb": 100.0})]
    assert [a.level for a in A.evaluate(_metrics(20), ev, CFG, {}) if a.id == "host_memory"] == ["red"]


def test_red_sorted_first():
    m = _metrics(30, clipfrac=0.5)
    m[-1]["err/invariant"] = 1.0
    levels = [a.level for a in A.evaluate(m, [], CFG, {})]
    assert levels == sorted(levels, key=A.LEVEL_ORDER.get) and levels[0] == "red"


# ---------------------------------------------------------------------------------------------------- P2 rules
def _elo(points):
    return dict(curve=[dict(update=10 * (i + 1), elo=e, se=se) for i, (e, se) in enumerate(points)])


def test_truncation_and_eval_finished():
    assert ids(A.evaluate(_metrics(20, trunc_rate=0.1), [], CFG, {})) == set()
    assert "truncation" in ids(A.evaluate(_metrics(20, trunc_rate=0.3), [], CFG, {}))
    ev_ok = [{"update": 10, "eval/random/finished": 1.0, "eval/u5/finished": 0.99}]
    ev_bad = ev_ok + [{"update": 20, "eval/random/finished": 1.0, "eval/heuristic/finished": 0.9}]
    assert A.rule_eval_finished(ev_ok, A.THRESHOLDS) == []
    a = A.rule_eval_finished(ev_bad, A.THRESHOLDS)
    assert len(a) == 1 and "heuristic 0.90" in a[0].detail and a[0].update == 20


def test_elo_regression_needs_two_hits_beyond_se():
    th = A.THRESHOLDS
    assert A.rule_elo_regression(_elo([(0, 10), (100, 10), (200, 10), (150, 10)]), th) == []         # one hit
    assert A.rule_elo_regression(_elo([(0, 10), (200, 10), (180, 10), (175, 10)]), th) == []         # within 2 SE
    a = A.rule_elo_regression(_elo([(0, 10), (200, 10), (150, 10), (140, 10)]), th)
    assert len(a) == 1 and "u20" in a[0].detail
    assert A.rule_elo_regression(_elo([(0, 10), (200, 40), (150, 40), (140, 40)]), th) == []         # wide SE


def test_forgetting():
    th = A.THRESHOLDS
    r = {"update": 100, "eval/random/score": 0.2, "eval/u10/score": 0.3, "eval/u10/n": 64.0,
         "eval/u60/score": 0.6, "eval/u70/score": 0.55, "eval/u80/score": 0.52, "eval/u90/score": 0.5,
         "eval/u90/n": 64.0}
    assert A.rule_forgetting([r], th) == []                     # u10 is not among the 4 most recent; random ignored
    r2 = dict(r, **{"eval/u80/score": 0.40, "eval/u80/n": 64.0})
    a = A.rule_forgetting([r2], th)
    assert len(a) == 1 and "u80" in a[0].detail
    assert A.rule_forgetting([dict(r2, **{"eval/u80/n": 8.0})], th) == []      # too few games


def test_plateau_and_pfsp_entropy():
    th = A.THRESHOLDS
    rising = _elo([(100 * i, 10) for i in range(10)])
    flat = _elo([(100 * i, 10) for i in range(5)] + [(400 + i, 10) for i in range(5)])
    assert A.rule_plateau(rising, th) == []
    a = A.rule_plateau(flat, th)
    assert len(a) == 1 and a[0].level == "info"
    uni = [dict(league=dict(pfsp_p=[0.25] * 4, n_filled=4, pfsp_entropy=A.math.log(4)))]
    peaked = [dict(league=dict(pfsp_p=[0.97, 0.01, 0.01, 0.01], n_filled=4, pfsp_entropy=0.17))]
    assert A.rule_pfsp_entropy(uni, th) == []
    assert A.rule_pfsp_entropy(peaked, th)[0].level == "info"
    assert A.rule_pfsp_entropy([dict(league={})], th) == []
