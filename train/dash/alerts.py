"""Run status and the core alert rules (docs/design/13-training-dashboard.md, Alerts), as pure functions over loaded
series so the dashboard server and a future CLI watcher share them. All thresholds live in THRESHOLDS.

Inputs: `metrics` / `evals` = deduped metric / eval lines (train/dash/loaders.py RunLog.split), `config` = config.json,
`heartbeat` = heartbeat.json (or None), `now` = the current time (seconds since the epoch), `elo` = loaders.load_elo
(the latest fit), `diags` = loaders.DiagCache summaries (per evaluation, ascending).
Output: [Alert] (level 'red' / 'amber' / 'info'), most severe first.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from train.dash.loaders import finite, median

THRESHOLDS = dict(
    window=10,                    # recent metric lines most rules look at
    # status / stalled
    stall_min_s=600.0,            # no heartbeat in train phase for max(this, stall_period_mult x median period)
    stall_period_mult=5.0,
    compile_max_s=45 * 60.0,      # compiling longer than this
    eval_mult=3.0,                # eval longer than this x the median eval_seconds (at least stall_min_s)
    crash_s=3600.0,               # a stale heartbeat older than this is reported as crashed rather than stalled
    # PPO health
    kl_mult=2.0, kl_hits=3, kl_of=5,         # approx KL > kl_mult x target_kl in kl_hits of the last kl_of lines
    epochs_min=0.25, epochs_lines=10,        # epochs used < epochs_min for epochs_lines lines (KL-limited)
    clip_max=0.3,                            # median clip fraction over the window
    entropy_frac=0.25,                       # entropy median < this x the early (first window) median
    ev_after=500, ev_amber=0.2, ev_red=0.0, ev_drop=0.3,
    grad_mult=5.0, grad_hist=100,            # latest grad norm > grad_mult x median of the last grad_hist lines
    # system
    throughput_frac=0.7, throughput_hist_s=3600.0,
    gpu_mem_frac=0.92,
    host_mem_amber=0.85, host_mem_red=0.93, host_avail_red_gb=2.0,
    # behaviour / evaluation / league (P2)
    trunc_max=0.2,                           # median truncation rate over the window
    eval_finished_min=0.98,                  # any opponent's finished fraction at the latest evaluation
    elo_reg_se=2.0, elo_reg_hits=2,          # the last elo_reg_hits snapshots < trailing max - elo_reg_se x SE
    forget_score=0.45, forget_recent=4, forget_min_games=20,   # latest snapshot's score vs a recent snapshot
    plateau_evals=5, plateau_min_points=8,   # best of the last plateau_evals snapshots not above the earlier best + SE
    pfsp_entropy_frac=0.5, pfsp_min_filled=4,   # PFSP weight entropy < this x log(#filled slots)
)

LEVEL_ORDER = {"red": 0, "amber": 1, "info": 2}


@dataclass
class Alert:
    id: str
    level: str
    title: str
    detail: str
    update: int | None = None

    def to_json(self):
        return asdict(self)


# ---------------------------------------------------------------------------------------------------- status
def _period(metrics, key="ts"):
    """Median seconds between consecutive metric lines (None if unknown)."""
    ts = [r[key] for r in metrics if finite(r.get(key))]
    return median([b - a for a, b in zip(ts, ts[1:]) if b > a])


def run_status(metrics, evals, heartbeat, now, log_mtime=None, th=THRESHOLDS):
    """dict(status, phase, hb_age, log_age, reason). status: live / compiling / evaluating / stalled / finished /
    crashed / unknown. Stall thresholds follow the design: max(10 min, 5x median log period) in train phase,
    compiling > 45 min, eval > 3x median eval cost. A stale heartbeat past crash_s reads as crashed (the trainer
    writes no crash marker; a process that died and one that hangs look the same until then)."""
    last_ts = max([r["ts"] for r in metrics + evals if finite(r.get("ts"))], default=None)
    if last_ts is None and log_mtime is not None:
        last_ts = log_mtime
    log_age = now - last_ts if last_ts is not None else None
    period = _period(metrics) or 0.0
    stall_s = max(th["stall_min_s"], th["stall_period_mult"] * period)
    out = dict(phase=None, hb_age=None, log_age=log_age, stall_s=stall_s)
    if not heartbeat:   # runs from before heartbeat.json: log age only
        if log_age is None:
            return dict(out, status="unknown", reason="no heartbeat and no log timestamps")
        if log_age <= stall_s:
            return dict(out, status="live", reason="recent log line (no heartbeat.json)")
        return dict(out, status="crashed" if log_age > th["crash_s"] else "stalled",
                    reason=f"no log line for {log_age / 60:.0f} min (no heartbeat.json)")
    phase = heartbeat.get("phase")
    hb_age = now - heartbeat["ts"] if finite(heartbeat.get("ts")) else None
    out.update(phase=phase, hb_age=hb_age)
    if phase == "done":
        return dict(out, status="finished", reason="trainer wrote phase done")
    if hb_age is None:
        return dict(out, status="unknown", reason="heartbeat without a timestamp")
    if phase == "compiling":
        limit, live = th["compile_max_s"], "compiling"
    elif phase == "eval":
        med = median([r.get("eval_seconds") for r in evals])
        limit, live = max(th["stall_min_s"], th["eval_mult"] * (med or 0.0)), "evaluating"
    else:   # train / ckpt (rewritten every update)
        limit, live = stall_s, "live"
    if hb_age <= limit:
        return dict(out, status=live, reason=f"heartbeat {hb_age:.0f}s ago in phase {phase}")
    status = "crashed" if hb_age > max(th["crash_s"], limit) else "stalled"
    return dict(out, status=status, reason=f"no heartbeat for {hb_age / 60:.0f} min in phase {phase} "
                                           f"(limit {limit / 60:.0f} min)")


# ---------------------------------------------------------------------------------------------------- helpers
def _vals(rows, key):
    return [r.get(key) for r in rows if key in r]


def _last_update(rows):
    return rows[-1].get("update") if rows else None


def _nonfinite_keys(rec):
    return [k for k, v in rec.items() if isinstance(v, float) and not math.isfinite(v)
            and not k.startswith(("gpu/", "host/"))]   # gpu/host fields are NaN when unavailable


# ---------------------------------------------------------------------------------------------------- rules
def rule_nonfinite(metrics, th):
    w = metrics[-th["window"]:]
    bad = []
    for r in w:
        keys = [k for k, v in r.items() if (k.startswith("nonfinite/") or k in ("skipped_nonfinite_grad",
                                                                                 "belief/nonfinite"))
                and finite(v) and v > 0]
        keys += _nonfinite_keys(r)
        if keys:
            bad.append((r.get("update"), keys))
    if not bad:
        return []
    u, keys = bad[-1]
    return [Alert("nonfinite", "red", "Non-finite values",
                  f"{len(bad)} of the last {len(w)} lines; latest at update {u}: {', '.join(sorted(set(keys))[:6])}", u)]


def rule_engine_errors(metrics, th):
    w = metrics[-th["window"]:]
    tot = {}
    for r in w:
        for k, v in r.items():
            if k.startswith("err/") and k != "err/turn_cap" and finite(v) and v > 0:   # turn_cap = truncation stat
                tot[k] = tot.get(k, 0) + v
    if not tot:
        return []
    desc = ", ".join(f"{k[4:]} {v:.0f}" for k, v in sorted(tot.items(), key=lambda x: -x[1]))
    return [Alert("engine_errors", "red", "Engine error bits", f"episode ends with errors in the last {len(w)} "
                  f"lines: {desc}", _last_update(metrics))]


def rule_status(status, th):
    s = status.get("status")
    if s in ("stalled", "crashed"):
        return [Alert(s, "red", "Run crashed?" if s == "crashed" else "Run stalled", status.get("reason", ""))]
    return []


def rule_kl_spike(metrics, config, th):
    tk = config.get("target_kl")
    if not finite(tk) or tk <= 0:
        return []
    w = [v for v in _vals(metrics, "approx_kl")[-th["kl_of"]:] if finite(v)]
    hits = sum(v > th["kl_mult"] * tk for v in w)
    if hits >= th["kl_hits"]:
        return [Alert("kl_spike", "amber", "Approx KL spike", f"approx KL > {th['kl_mult']:g}x target ({tk:g}) in "
                      f"{hits} of the last {len(w)} lines (latest {w[-1]:.4f})", _last_update(metrics))]
    return []


def rule_kl_limited(metrics, th):
    n = th["epochs_lines"]
    w = [v for v in _vals(metrics, "epochs_used")[-n:] if finite(v)]
    if len(w) >= n and all(v < th["epochs_min"] for v in w):
        return [Alert("kl_limited", "amber", "KL-limited epochs", f"epochs used < {th['epochs_min']:g} for the last "
                      f"{n} lines (median {median(w):.2f}): target KL stops the update early; lower lr?",
                      _last_update(metrics))]
    return []


def rule_clip(metrics, th):
    w = _vals(metrics, "clipfrac")[-th["window"]:]
    m = median(w)
    if m is not None and len(w) >= th["window"] and m > th["clip_max"]:
        return [Alert("clip", "amber", "High clip fraction", f"median clip fraction {m:.2f} > {th['clip_max']:g} over "
                      f"the last {len(w)} lines", _last_update(metrics))]
    return []


def rule_entropy(metrics, th):
    v = _vals(metrics, "entropy")
    n = th["window"]
    if len(v) < 2 * n:
        return []
    early, late = median(v[:n]), median(v[-n:])
    if early and late is not None and early > 0 and late < th["entropy_frac"] * early:
        return [Alert("entropy_collapse", "amber", "Entropy collapse", f"policy entropy {late:.3f} vs {early:.3f} "
                      f"early (< {th['entropy_frac']:g}x)", _last_update(metrics))]
    return []


def rule_explained_var(metrics, th):
    rows = [r for r in metrics if finite(r.get("explained_var"))]
    if not rows:
        return []
    w = [r["explained_var"] for r in rows[-th["window"]:]]
    m = median(w)
    u = rows[-1].get("update") or 0
    out = []
    if u >= th["ev_after"]:
        if m < th["ev_red"]:
            out.append(Alert("explained_var", "red", "Negative explained variance",
                             f"median EV {m:.2f} < {th['ev_red']:g} after {u} updates", u))
        elif m < th["ev_amber"]:
            out.append(Alert("explained_var", "amber", "Low explained variance",
                             f"median EV {m:.2f} < {th['ev_amber']:g} after {u} updates", u))
    if not out and len(rows) >= 2 * th["window"]:   # drop from the trailing max of window medians
        n = th["window"]
        meds = [median([r["explained_var"] for r in rows[i:i + n]]) for i in range(0, len(rows) - n + 1)]
        peak = max(meds[:-1])
        if peak - m > th["ev_drop"]:
            out.append(Alert("explained_var_drop", "amber", "Explained variance dropped",
                             f"median EV {m:.2f}, down {peak - m:.2f} from its trailing max {peak:.2f}", u))
    return out


def rule_grad_norm(metrics, th):
    v = [x for x in _vals(metrics, "grad_norm") if finite(x)]
    if len(v) < th["window"]:
        return []
    med = median(v[-th["grad_hist"]:-1])
    if med and v[-1] > th["grad_mult"] * med:
        return [Alert("grad_spike", "amber", "Gradient-norm spike", f"grad norm {v[-1]:.3g} > {th['grad_mult']:g}x the "
                      f"median {med:.3g}", _last_update(metrics))]
    return []


def rule_throughput(metrics, th):
    key = "battles_per_sec" if any("battles_per_sec" in r for r in metrics) else "env_steps_per_sec"
    rows = [r for r in metrics if finite(r.get(key))]
    if len(rows) < 2 * th["window"]:
        return []
    recent = median([r[key] for r in rows[-5:]])
    if finite(rows[-1].get("ts")):
        t1 = rows[-1]["ts"]
        hist = [r[key] for r in rows[:-5] if finite(r.get("ts")) and r["ts"] >= t1 - th["throughput_hist_s"]]
    else:
        hist = [r[key] for r in rows[-100:-5]]
    ref = median(hist)
    if ref and recent is not None and recent < th["throughput_frac"] * ref:
        return [Alert("throughput", "amber", "Throughput drop", f"{key} {recent:.3g} < {th['throughput_frac']:g}x the "
                      f"trailing median {ref:.3g}", _last_update(metrics))]
    return []


def rule_gpu_memory(metrics, th):
    rows = [r for r in metrics if finite(r.get("gpu/peak_bytes_in_use")) and finite(r.get("gpu/bytes_limit"))
            and r["gpu/bytes_limit"] > 0]
    if not rows:
        return []
    r = rows[-1]
    frac = r["gpu/peak_bytes_in_use"] / r["gpu/bytes_limit"]
    if frac > th["gpu_mem_frac"]:
        return [Alert("gpu_memory", "amber", "GPU memory high", f"peak {r['gpu/peak_bytes_in_use']:.1f} of "
                      f"{r['gpu/bytes_limit']:.1f} GB ({frac:.0%})", r.get("update"))]
    return []


def host_mem_frac(rec):
    """(used fraction, available GB) from a line's host/* fields, or (None, None)."""
    a, t = rec.get("host/mem_available_gb"), rec.get("host/mem_total_gb")
    if finite(a) and finite(t) and t > 0:
        return 1.0 - a / t, a
    return None, None


def rule_host_memory(metrics, evals, th):
    rows = [r for r in metrics + evals if host_mem_frac(r)[0] is not None]
    if not rows:
        return []
    r = max(rows, key=lambda x: (x.get("ts") or 0, x.get("update") or 0))
    frac, avail = host_mem_frac(r)
    desc = f"{frac:.0%} used, {avail:.1f} GB available"
    if frac > th["host_mem_red"] or avail < th["host_avail_red_gb"]:
        return [Alert("host_memory", "red", "Host memory critical", desc, r.get("update"))]
    if frac > th["host_mem_amber"]:
        return [Alert("host_memory", "amber", "Host memory high", desc, r.get("update"))]
    return []


def rule_truncation(metrics, th):
    w = _vals(metrics, "trunc_rate")[-th["window"]:]
    m = median(w)
    if m is not None and len(w) >= th["window"] and m > th["trunc_max"]:
        return [Alert("truncation", "amber", "High truncation rate", f"median {m:.2f} of finished battles hit the turn "
                      f"cap over the last {len(w)} lines (> {th['trunc_max']:g})", _last_update(metrics))]
    return []


def rule_eval_finished(evals, th):
    rows = [r for r in evals if any(k.endswith("/finished") for k in r)]
    if not rows:
        return []
    r = rows[-1]
    bad = {k[5:-9]: v for k, v in r.items() if k.startswith("eval/") and k.endswith("/finished") and finite(v)
           and v < th["eval_finished_min"]}
    if not bad:
        return []
    desc = ", ".join(f"{k} {v:.2f}" for k, v in sorted(bad.items(), key=lambda x: x[1]))
    return [Alert("eval_unfinished", "amber", "Evaluation battles unfinished", f"finished fraction < "
                  f"{th['eval_finished_min']:g} at update {r.get('update')}: {desc} (raise eval_steps?)", r.get("update"))]


def _curve(elo):
    return [c for c in ((elo or {}).get("curve") or []) if finite(c.get("elo"))]


def _se(c):
    return c.get("se") if finite(c.get("se")) else 0.0


def rule_elo_regression(elo, th):
    """The last elo_reg_hits snapshots each below the best earlier snapshot by more than elo_reg_se combined SEs."""
    cv = _curve(elo)
    k = th["elo_reg_hits"]
    if len(cv) < k + 2:
        return []
    for i in range(len(cv) - k, len(cv)):
        best = max(cv[:i], key=lambda c: c["elo"])
        if not cv[i]["elo"] < best["elo"] - th["elo_reg_se"] * math.hypot(_se(cv[i]), _se(best)):
            return []
    best = max(cv[:-k], key=lambda c: c["elo"])
    last = cv[-1]
    return [Alert("elo_regression", "amber", "Elo regression", f"the last {k} snapshots sit more than "
                  f"{th['elo_reg_se']:g} SE below the best (u{best['update']} {best['elo']:.0f}); latest u{last['update']} "
                  f"{last['elo']:.0f}", last["update"])]


def rule_forgetting(evals, th):
    """The latest snapshot scores < forget_score against one of the forget_recent most recent earlier snapshots."""
    rows = [r for r in evals if any(k.startswith("eval/u") for k in r)]
    if not rows:
        return []
    r = rows[-1]
    opp = {}
    for k, v in r.items():
        parts = k.split("/")
        if len(parts) == 3 and parts[0] == "eval" and parts[1][:1] == "u" and parts[1][1:].isdigit():
            opp.setdefault(parts[1], {})[parts[2]] = v
    recent = sorted(opp, key=lambda p: int(p[1:]))[-th["forget_recent"]:]
    bad = []
    for p in recent:
        sc, n = opp[p].get("score", opp[p].get("win")), opp[p].get("n")
        if finite(sc) and sc < th["forget_score"] and (not finite(n) or n >= th["forget_min_games"]):
            bad.append((p, sc, n))
    if not bad:
        return []
    desc = ", ".join(f"vs {p} {sc:.2f}" + (f" ({n:.0f} games)" if finite(n) else "") for p, sc, n in bad)
    return [Alert("forgetting", "amber", "Forgetting?", f"snapshot u{r.get('update')} scores < {th['forget_score']:g} "
                  f"against recent snapshots: {desc}", r.get("update"))]


def rule_plateau(elo, th):
    cv = _curve(elo)
    n = th["plateau_evals"]
    if len(cv) < max(th["plateau_min_points"], n + 1):
        return []
    best_old = max(cv[:-n], key=lambda c: c["elo"])
    best_new = max(cv[-n:], key=lambda c: c["elo"])
    if best_new["elo"] <= best_old["elo"] + math.hypot(_se(best_new), _se(best_old)):
        return [Alert("plateau", "info", "Elo plateau", f"best of the last {n} snapshots ({best_new['elo']:.0f}, "
                      f"u{best_new['update']}) is within 1 SE of the earlier best ({best_old['elo']:.0f}, "
                      f"u{best_old['update']})", cv[-1]["update"])]
    return []


def rule_pfsp_entropy(diags, th):
    lg = next((d.get("league") for d in reversed(diags or []) if (d.get("league") or {}).get("pfsp_p")), None)
    if not lg:
        return []
    nf = lg.get("n_filled") or 0
    h = lg.get("pfsp_entropy")
    if nf < th["pfsp_min_filled"] or not finite(h):
        return []
    hmax = math.log(nf)
    if h < th["pfsp_entropy_frac"] * hmax:
        return [Alert("pfsp_entropy", "info", "Low PFSP entropy", f"opponent-sampling entropy {h:.2f} < "
                      f"{th['pfsp_entropy_frac']:g} x log({nf} filled slots) = {hmax:.2f}: a few snapshots dominate")]
    return []


def evaluate(metrics, evals, config, status, th=THRESHOLDS, elo=None, diags=None):
    """All rules -> [Alert], red first."""
    out = []
    out += rule_status(status or {}, th)
    out += rule_nonfinite(metrics, th)
    out += rule_engine_errors(metrics, th)
    out += rule_host_memory(metrics, evals, th)
    out += rule_kl_spike(metrics, config or {}, th)
    out += rule_kl_limited(metrics, th)
    out += rule_clip(metrics, th)
    out += rule_entropy(metrics, th)
    out += rule_explained_var(metrics, th)
    out += rule_grad_norm(metrics, th)
    out += rule_throughput(metrics, th)
    out += rule_gpu_memory(metrics, th)
    out += rule_truncation(metrics, th)
    out += rule_eval_finished(evals, th)
    out += rule_elo_regression(elo, th)
    out += rule_forgetting(evals, th)
    out += rule_plateau(elo, th)
    out += rule_pfsp_entropy(diags, th)
    return sorted(out, key=lambda a: LEVEL_ORDER.get(a.level, 9))
