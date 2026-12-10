"""Cost of jit(vmap(train.knowledge.knowledge)) on a batch of fixture observations with a Bo1-sized belief.
Usage: uv run python scripts/agent/kn_bench.py [module (default train.knowledge)] [batch]"""
import importlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from train.belief_obs import BeliefObs
from vgcjax.env.obs import Obs

KN = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "train.knowledge")
B = int(sys.argv[2]) if len(sys.argv) > 2 else 256
K = np.load("data/priors/set_priors_bo1.npz")["skel_item"].shape[1]
z = np.load("tests/fixtures/arena/ref_obs.npz")
keys = sorted({k.rsplit("/", 1)[0] for k in z.files})[:B]
flds = [f for f in Obs.__dataclass_fields__]


def get(key, f):
    if f"{key}/{f}" in z.files:
        return z[f"{key}/{f}"]
    from vgcjax.env import obs as OB
    return np.zeros((2, 4, OB.NVOL), np.int16)        # fixture predates obs.vol


obs = Obs(**{f: jnp.asarray(np.stack([get(keys[i % len(keys)], f) for i in range(B)])) for f in flds})
rng = np.random.default_rng(0)
p = rng.random((B, 6, K)).astype(np.float32)
bel = BeliefObs(p=jnp.asarray(p), item=jnp.asarray(rng.integers(0, 50, (B, 6, K)), jnp.int16),
                ability=jnp.asarray(rng.integers(0, 50, (B, 6, K)), jnp.int16),
                nature=jnp.asarray(rng.integers(0, 25, (B, 6, K)), jnp.int16),
                moves=jnp.asarray(rng.integers(0, 400, (B, 6, K, 4)), jnp.int16),
                sp_mean=jnp.asarray(rng.random((B, 6, 6)), jnp.float32), sp_std=jnp.zeros((B, 6, 6)),
                flags=jnp.zeros((B, 6, 3)))
f = jax.jit(jax.vmap(KN.knowledge))
t0 = time.time()
jax.block_until_ready(f(obs, bel))
t1 = time.time()
n = 20
for _ in range(n):
    jax.block_until_ready(f(obs, bel))
t2 = time.time()
print(f"K={K} B={B}: compile+first {t1 - t0:.1f}s, steady {1000 * (t2 - t1) / n:.2f} ms/call")
