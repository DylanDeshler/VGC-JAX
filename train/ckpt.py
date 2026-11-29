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


def load(path, template):
    """Restore into the structure / shapes / dtypes of `template`."""
    with open(path, "rb") as f:
        return serialization.from_bytes(template, f.read())
