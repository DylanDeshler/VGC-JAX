"""Checkpoints: flax.serialization msgpack of host pytrees, written atomically (tmp + rename)."""
from __future__ import annotations

import os

import jax
from flax import serialization


def save(path, tree):
    data = serialization.to_bytes(jax.device_get(tree))
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def load(path, template, fill_missing=False):
    """Restore into the structure / shapes / dtypes of `template`. fill_missing: dict keys the file lacks (a newer
    template, e.g. new hyperparameters) and arrays whose shape changed (a resized head, e.g. the scalar value head
    -> HL-Gauss bins, with its optimizer moments) keep the template's values instead of failing."""
    with open(path, "rb") as f:
        data = f.read()
    if not fill_missing:
        return serialization.from_bytes(template, data)
    state = serialization.msgpack_restore(data)
    return serialization.from_state_dict(template, _fill(serialization.to_state_dict(template), state))


def _fill(tmpl, state):
    if isinstance(tmpl, dict) and isinstance(state, dict):
        return {k: (_fill(v, state[k]) if k in state else v) for k, v in tmpl.items()}
    if hasattr(tmpl, "shape") and hasattr(state, "shape") and tuple(tmpl.shape) != tuple(state.shape):
        return tmpl
    return state


def saved_keys(path, where):
    """The keys of the dict at path `where` (a tuple of keys) inside the checkpoint file."""
    with open(path, "rb") as f:
        state = serialization.msgpack_restore(f.read())
    for k in where:
        state = state[k]
    return set(state)
