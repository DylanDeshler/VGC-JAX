"""Microbenchmark of damage() alone at the outgoing-calc shape [B, 4 own, 4 moves, 4 opp, K].
Usage: uv run python scripts/agent/kn_bench_damage.py module [B]"""
import importlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

KN = importlib.import_module(sys.argv[1])
B = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 2048
K = 16
r = np.random.default_rng(0)
i = lambda hi, *s: jnp.asarray(r.integers(1, hi, (B,) + s), jnp.int32)   # noqa: E731
args = dict(move=i(500, 4, 4, 1, 1), a_types=i(18, 4, 1, 1, 1, 2), a_stats=jnp.asarray(r.integers(50, 200, (B, 4, 1, 1, 1, 5)), jnp.float32),
            a_boosts=jnp.zeros((B, 4, 1, 1, 1, 7)), a_item=i(170, 4, 1, 1, 1), a_ability=i(220, 4, 1, 1, 1),
            a_burn=jnp.zeros((B, 4, 1, 1, 1), bool), d_types=i(18, 1, 1, 4, 1, 2),
            d_stats=jnp.asarray(r.integers(50, 200, (B, 1, 1, 4, K, 5)), jnp.float32), d_boosts=jnp.zeros((B, 1, 1, 4, K, 7)),
            d_item=i(170, 1, 1, 4, K), d_ability=i(220, 1, 1, 4, K), d_maxhp=jnp.full((B, 1, 1, 4, K), 180.0),
            d_hp_frac=jnp.ones((B, 1, 1, 4, 1)), weather=jnp.zeros((B,), jnp.int32), screens_phys=jnp.zeros((B,), bool),
            screens_spec=jnp.zeros((B,), bool), n_targets=jnp.full((B, 4, 4, 1, 1), 2))
if "--kw" in sys.argv:   # dynamic keyword inputs, as knowledge() passes them
    args.update(terrain=jnp.full((B,), 104, jnp.int32), gravity=jnp.zeros((B,), bool),
                a_hp_frac=jnp.ones((B, 4, 1, 1, 1)), a_fainted=jnp.zeros((B,)), a_status=i(3, 4, 1, 1, 1),
                d_status=i(3, 1, 1, 4, 1), a_species=i(300, 4, 1, 1, 1), d_species=i(300, 1, 1, 4, 1),
                a_grounded=jnp.ones((B, 4, 1, 1, 1), bool), d_grounded=jnp.ones((B, 1, 1, 4, K), bool),
                fairy_aura=jnp.zeros((B,), bool))
f = jax.jit(jax.vmap(lambda a: KN.damage(**a)))
jax.block_until_ready(f(args))
t = time.time()
for _ in range(20):
    jax.block_until_ready(f(args))
print(f"{sys.argv[1]}: damage {1000 * (time.time() - t) / 20:.2f} ms")
