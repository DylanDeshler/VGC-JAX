"""Pass / fail check of a GPU smoke segment before the long run continues (scripts/gpu/run_gpu.sh).

Reads {run}/train_log.jsonl (+ the nvidia-smi samples run_gpu.sh writes) and exits 0 on PASS, 1 on FAIL, printing
every check. Thresholds are deliberately loose: the point is to catch a broken run (non-finite values, engine
errors, no evaluation / replays, memory at the limit), not to judge learning after a few dozen updates.

    python scripts/gpu/gate.py runs/pilot/md1 [--gpu-csv logs/gpu_mem.csv] [--min-updates 40]
"""
import argparse
import csv
import json
import math
import os
import sys

ERR_OK = {"err/turn_cap"}          # a truncation statistic, not an engine error


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--gpu-csv", default="")
    ap.add_argument("--min-updates", type=int, default=40)
    a = ap.parse_args(argv)
    lines = [json.loads(x) for x in open(os.path.join(a.run, "train_log.jsonl")) if x.strip()]
    res = []

    def check(name, ok, detail=""):
        res.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    upd = max((l.get("update", 0) for l in lines), default=0)
    check("updates", upd >= a.min_updates, f"last update {upd} (need >= {a.min_updates})")

    bad = []
    for l in lines:
        for k, v in l.items():
            if isinstance(v, float) and not math.isfinite(v):
                bad.append((l.get("update"), k))
            if (k.startswith("nonfinite/") or k in ("skipped_nonfinite_grad", "belief/nonfinite")) and v:
                bad.append((l.get("update"), k))
    check("finite", not bad, f"{bad[:5]}")

    errs = [(l.get("update"), k, v) for l in lines for k, v in l.items()
            if k.startswith("err/") and k not in ERR_OK and v]
    check("engine errors", not errs, f"{errs[:5]}")

    ev = [l for l in lines if "eval/elo" in l]
    check("evaluation ran", bool(ev), f"{len(ev)} eval lines")
    if ev:
        fin = min(v for l in ev for k, v in l.items() if k.endswith("/finished"))
        check("eval battles finish", fin >= 0.98, f"min finished {fin:.3f}")
        cap = sum(l.get("replays/captured", 0) for l in ev)
        check("replays captured", cap > 0, f"{cap} captured")

    met = [l for l in lines if "entropy" in l]
    if met:
        last = met[-1]
        check("entropy alive", last["entropy"] > 0.05, f"{last['entropy']:.3f}")
        bps = [l["battles_per_sec"] for l in met[-5:] if "battles_per_sec" in l]
        print(f"INFO  throughput  battles/s {bps}  sec/update {[round(l.get('sec_per_update', 0), 2) for l in met[-5:]]}")
        print(f"INFO  ppo  ev {last.get('explained_var')}  kl {last.get('approx_kl')}  clip {last.get('clipfrac')}  "
              f"epochs {last.get('epochs_used')}  trunc {last.get('trunc_rate')}")

    host = [l for l in lines if "host/mem_available_gb" in l]
    if host:
        avail = min(l["host/mem_available_gb"] for l in host)
        check("host memory headroom", avail >= 2.0, f"min available {avail:.1f} GB, peak rss "
              f"{max(l.get('host/hwm_gb', 0) for l in host):.1f} GB")

    if a.gpu_csv and os.path.exists(a.gpu_csv):
        rows = list(csv.reader(open(a.gpu_csv)))
        used = [float(r[1]) for r in rows if len(r) >= 3 and r[1].strip().replace(".", "").isdigit()]
        tot = [float(r[2]) for r in rows if len(r) >= 3 and r[2].strip().replace(".", "").isdigit()]
        if used and tot:
            frac = max(used) / max(tot)
            check("gpu memory headroom", frac <= 0.97, f"peak {max(used):.0f} / {max(tot):.0f} MiB ({frac:.0%})")

    ok = all(res)
    print("GATE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
