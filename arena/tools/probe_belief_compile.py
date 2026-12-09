"""Compile cost of the training belief step (vgcjax/agent/tracker.py belief_step) on CPU at batch 1, as the policy
client runs it (arena/policy/agent.py). Lowers and compiles only; nothing runs the engine step.

    MEM_CAP_GB=8 bash scripts/memguard.sh uv run python -m arena.tools.probe_belief_compile [--fallback 0|1]

Prints the lower / compile wall times and the process's peak RSS (ru_maxrss) after each phase.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time


def _rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 30) if sys.platform == "darwin" else r / (1 << 20), 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fallback", type=int, default=0)
    ap.add_argument("--budget", default="1,1,1", help="n_taken,n_dealt,n_speed (train/pilot_ppo.py defaults)")
    a = ap.parse_args(argv)
    import jax
    import jax.numpy as jnp
    from arena.policy import belief as AB
    out = dict(rss0_gb=_rss_gb())
    nt, nd, ns = (int(x) for x in a.budget.split(","))
    t0 = time.time()
    f, args = AB.belief_step_fn(n_taken=nt, n_dealt=nd, n_speed=ns, fallback=bool(a.fallback), abstract=True)
    lowered = jax.jit(f).lower(*args)
    out["lower_s"] = round(time.time() - t0, 1)
    out["rss_lower_gb"] = _rss_gb()
    t1 = time.time()
    lowered.compile()
    out["compile_s"] = round(time.time() - t1, 1)
    out["rss_compile_gb"] = _rss_gb()
    out.update(fallback=a.fallback, budget=a.budget, jax=jax.__version__, backend=jax.default_backend())
    del jnp
    print(json.dumps(out))


if __name__ == "__main__":
    main()
