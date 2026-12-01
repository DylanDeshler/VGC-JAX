"""Call-tree profile of the traced engine step (no compile): traced ops attributed to the vgcjax call chain that
emitted them, aggregated per (function, call line) path, plus per-function totals and call-site counts (how many
distinct call chains inline a copy of each function). Finds duplicated heavy routines (program size drivers).

    PYTHONPATH=. uv run python scripts/perf/op_tree.py [--min 20000] [--depth 8] [--top 40]
"""
import argparse
import collections

import jax
import jax.numpy as jnp

from vgcjax.battle import step as STEP
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex
from vgcjax.env import teambank as TB
from vgcjax.env.autoreset import AutoResetEnv


def chain(e):
    tb = e.source_info.traceback
    if tb is None:
        return ()
    fr = [f for f in tb.frames if "/vgcjax/" in f.file_name]
    # frames are innermost first; the call line of frame i is the line executing in frame i
    return tuple(f"{f.file_name.split('vgcjax/')[1]}:{f.function_name}:{f.line_num}" for f in reversed(fr))


def collect(jx):
    out = collections.Counter()

    def walk(j, prefix):
        for e in j.eqns:
            c = chain(e)
            out[prefix + c] += 1
            for p in e.params.values():
                for sub in (p if isinstance(p, (list, tuple)) else [p]):
                    if hasattr(sub, "jaxpr"):
                        walk(sub.jaxpr if hasattr(sub.jaxpr, "eqns") else sub.jaxpr.jaxpr, prefix)
                    elif hasattr(sub, "eqns"):
                        walk(sub, prefix)
    walk(jx.jaxpr, ())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=20000)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    dex = load_dex("impl")
    cfg = EngineConfig(stage="impl", max_turns=40, events=True)
    env = AutoResetEnv(cfg, dex, TB.load("data/teams/bank_core.npz"))
    es, _ = jax.eval_shape(env.reset, jax.random.PRNGKey(0))
    jx = jax.make_jaxpr(lambda s: STEP.step(s, jnp.zeros(2, jnp.int32), jax.random.PRNGKey(1), cfg, dex))(es.state)
    paths = collect(jx)
    total = sum(paths.values())
    print(f"total ops {total}  (no vgcjax frame: {paths[()]})")
    # inclusive per path prefix
    incl = collections.Counter()
    for p, n in paths.items():
        for i in range(1, len(p) + 1):
            incl[p[:i]] += n
    # per function: ops (inclusive, counted once per op) and distinct call sites (= copies)
    fn_ops, fn_sites = collections.Counter(), collections.defaultdict(set)
    for p, n in paths.items():
        seen = set()
        for i, fr in enumerate(p):
            fn = fr.rsplit(":", 1)[0]
            fn_sites[fn].add(p[:i] + (fn,))          # one inlined instance = the call chain up to (not into) fn
            if fn not in seen:
                fn_ops[fn] += n
                seen.add(fn)
    print(f"\n== functions by inclusive ops (copies = distinct inlined call chains)")
    for fn, n in fn_ops.most_common(a.top):
        print(f"{n:9d} {100 * n / total:5.1f}%  copies {len(fn_sites[fn]):5d}  per-copy {n // max(len(fn_sites[fn]), 1):6d}  {fn}")
    print(f"\n== call tree (inclusive >= {a.min})")

    def show(prefix, depth):
        kids = sorted({p[:len(prefix) + 1] for p in incl if len(p) == len(prefix) + 1 and p[:len(prefix)] == prefix},
                      key=lambda k: -incl[k])
        for k in kids:
            if incl[k] < a.min:
                continue
            print(f"{'  ' * depth}{incl[k]:9d}  {k[-1]}")
            if depth + 1 < a.depth:
                show(k, depth + 1)
    show((), 0)


if __name__ == "__main__":
    main()
