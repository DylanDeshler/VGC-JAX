"""Side swap of a State (for perspective-symmetry tests, 08 §4 leak test 2, and seat randomisation checks)."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from vgcjax.battle import events as EV
from vgcjax.battle import state as S


def _flip_ref(r):
    r = jnp.asarray(r)
    return jnp.where(r >= 0, (r + 4) % 8, r).astype(r.dtype)


def swap_sides(st: S.State) -> S.State:
    flip0 = lambda x: x[::-1] if x.ndim >= 1 and x.shape[0] == 2 else x  # noqa: E731
    team = jax.tree_util.tree_map(flip0, st.team)
    sides = jax.tree_util.tree_map(flip0, st.sides)
    sides = sides.replace(side_cond_src=_flip_ref(sides.side_cond_src))
    fld = st.field.replace(dur_src=_flip_ref(st.field.dur_src))
    mons = jax.tree_util.tree_map(flip0, st.mons)
    meta = st.meta
    w = meta.winner
    meta = meta.replace(winner=jnp.where((w == 0) | (w == 1), 1 - w, w).astype(w.dtype),
                        faint_queue=_flip_ref(meta.faint_queue), faint_src=_flip_ref(meta.faint_src))
    q = st.queue
    q = q.replace(side=(1 - q.side).astype(q.side.dtype), original_target=_flip_ref(q.original_target))
    sc = st.scratch
    sc = sc.replace(move_actions=sc.move_actions[::-1], step_actor=_flip_ref(sc.step_actor))
    ev = st.events
    b = ev.buf
    is_move = b[:, 1] == EV.EV_MOVE
    slots = b[:, 5].astype(jnp.int32)
    swapped = ((slots & 3) << 2) | ((slots >> 2) & 3)
    b = b.at[:, 2].set(_flip_ref(b[:, 2])).at[:, 3].set(_flip_ref(b[:, 3]))
    b = b.at[:, 5].set(jnp.where(is_move, swapped, slots).astype(b.dtype))
    rv = S.unpack_revealed(ev.rev)
    rv = rv.replace(item=rv.item[::-1], ability=rv.ability[::-1], moves=rv.moves[::-1], taint=rv.taint[::-1],
                    prev=rv.prev.at[0].set(_flip_ref(rv.prev[0])).at[2].set(_flip_ref(rv.prev[2])))
    return st.replace(team=team, sides=sides, mons=mons, field=fld, meta=meta, queue=q, scratch=sc,
                      events=ev.replace(buf=b, rev=S.pack_revealed(rv),
                                        alias=_flip_ref(jnp.roll(ev.alias, 4))))   # Illusion: indexed by ref
