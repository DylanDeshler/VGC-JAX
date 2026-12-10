"""Accuracy of train/knowledge.py's damage calc vs PS getDamage on corpus sets (tests/unit/test_knowledge.py cases)."""
import sys
import numpy as np
sys.path.insert(0, "tests/unit")
import test_knowledge as T
from harness.oracle_client import default_client
cases = T._cases(int(sys.argv[1]) if len(sys.argv) > 1 else 1000, seed=1)
req = [dict(attacker="|".join(a), defender="|".join(d), move=mv, roll=r, filler=T.FILLER) for a, d, mv in cases for r in (0, 15)]
with default_client() as cl:
    got = cl.call("damage", {"cases": req})
ps = np.asarray([g if g is not None else 0 for g in got], np.float64).reshape(-1, 2)[:, ::-1]
ours = np.asarray([T._ours(*c) for c in cases])
imm_ps, imm_us = ps[:, 1] == 0, ours[:, 2] > 0
hit = ~imm_ps & ~imm_us
rel = ours[hit, 1] / ps[hit, 1] - 1.0
print(f"{len(cases)} cases: immunity agreement {(imm_ps == imm_us).mean():.3f}; max-roll error median {np.median(np.abs(rel)):.3f}, "
      f"p90 {np.quantile(np.abs(rel), .9):.3f}, within 5% {np.mean(np.abs(rel) < .05):.1%}, mean bias {rel.mean():+.3f}")
bad = np.argsort(-np.abs(rel))[:12]
idx = np.flatnonzero(hit)
for i in bad:
    a, d, mv = cases[idx[i]]
    print(f"  {mv:16s} {a[0]:14s}({a[2]},{a[3]}) -> {d[0]:14s}({d[2]},{d[3]}): ours {ours[idx[i],1]:.0f} PS {ps[idx[i],1]:.0f}")
for i in np.flatnonzero(imm_ps != imm_us)[:8]:
    a, d, mv = cases[i]
    print(f"  immunity mismatch {mv} {a[0]} -> {d[0]}({d[3]}) PS {ps[i,1]:.0f} ours_immune {imm_us[i]}")
