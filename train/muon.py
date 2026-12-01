"""Muon for the pilot policy (optax): momentum SGD whose update for each 2D hidden weight matrix is orthogonalized with
a quintic Newton-Schulz iteration (Keller Jordan's reference coefficients), used on the transformer blocks' matrices
only; embeddings, input projections, heads, norms and biases stay on AdamW (as /research/cross_patch/muon.py).

Scaling 'match_rms_adamw' (Moonshot, "Muon is Scalable for LLM Training", 2025): update * 0.2 * sqrt(max(A, B)), so
the Muon update has AdamW's RMS (~0.2) and both groups share one learning rate and weight decay. Fused matrices are
orthogonalized per component: qkv as 3 column blocks (Q, K, V), SwiGLU w12 as 2 (gate, value).

The transform returns unit-learning-rate directions (decoupled weight decay included as + wd * W); the trainer
multiplies by the scheduled learning rate (train/ppo.py apply_lr), so the learning rate is a traced value and a
hyperparameter sweep never recompiles. `labels(params)` gives each leaf's group ('muon' / 'adam').
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G, steps=5):
    """Approximately orthogonalize a 2D matrix (singular values -> ~1) in bfloat16."""
    a, b, c = NS_COEFFS
    X = G.astype(jnp.bfloat16)
    transpose = X.shape[0] > X.shape[1]
    if transpose:
        X = X.T
    X = X / (jnp.linalg.norm(X.astype(jnp.float32)) + 1e-7).astype(jnp.bfloat16)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transpose:
        X = X.T
    return X.astype(G.dtype)


def _split_of(path):
    name = "/".join(str(getattr(k, "key", k)) for k in path)
    if name.endswith("qkv/kernel"):
        return 3
    if name.endswith("w12/kernel"):
        return 2
    return 1


def labels(params):
    """'muon' for the 2D kernels inside the transformer blocks (block*), 'adam' for everything else."""
    def lab(path, x):
        name = "/".join(str(getattr(k, "key", k)) for k in path)
        return "muon" if ("block" in name and name.endswith("kernel") and x.ndim == 2) else "adam"
    return jax.tree_util.tree_map_with_path(lab, params)


def scale_by_muon(momentum=0.95, nesterov=True, ns_steps=5):
    def init(params):
        return {"mu": jax.tree_util.tree_map(jnp.zeros_like, params)}

    def update(g, state, params=None):
        mu = jax.tree_util.tree_map(lambda m, x: momentum * m + x, state["mu"], g)
        d = jax.tree_util.tree_map(lambda m, x: momentum * m + x, mu, g) if nesterov else mu

        def orth(path, x):
            k = _split_of(path)
            A, B = x.shape
            parts = jnp.split(x, k, axis=1)
            o = jnp.concatenate([newton_schulz(p, ns_steps) for p in parts], axis=1)
            return o * 0.2 * jnp.sqrt(jnp.maximum(A, B // k)).astype(x.dtype)
        return jax.tree_util.tree_map_with_path(orth, d), {"mu": mu}
    return optax.GradientTransformation(init, update)


def make(params, max_grad_norm=1.0, momentum=0.95, b1=0.9, b2=0.95, weight_decay=0.0, kind="muon"):
    """Unit-lr optimizer: clip -> per-group direction (+ decoupled weight decay on matrices). kind 'adamw' puts every
    leaf on AdamW (the baseline)."""
    decay_mask = jax.tree_util.tree_map(lambda x: x.ndim >= 2, params)
    adam = optax.chain(optax.scale_by_adam(b1=b1, b2=b2, eps=1e-8), optax.add_decayed_weights(weight_decay, decay_mask))
    if kind == "adamw":
        inner = adam
    else:
        muon = optax.chain(scale_by_muon(momentum), optax.add_decayed_weights(weight_decay))
        inner = optax.multi_transform({"muon": muon, "adam": adam}, labels(params))
    return optax.chain(optax.clip_by_global_norm(max_grad_norm) if max_grad_norm > 0 else optax.identity(), inner)
