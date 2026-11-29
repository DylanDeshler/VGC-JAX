"""Bo1 reveals (vgcjax/battle/revealed.py) and the closed-sheet observation (EngineConfig.closed_sheets, env/obs.py).

Synthetic boards only (team preview applied, PublicEvents written with events.emit): nothing compiles the engine step.
  1. the reducer: which records reveal what, taints (Trick, Mega), the called-move / reflection / Trace / legality
     filters, first-reveal-wins, the five-move overflow;
  2. leak property: perturbing every hidden opponent field (sheet items / abilities / natures / moves, held items,
     abilities, can_mega, SP, stats, PP) never changes the closed-sheet observation, and every opponent item / ability
     / move it shows appeared in some PublicEvent record.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vgcjax.battle import events as EV
from vgcjax.battle import init as INIT
from vgcjax.battle import revealed as RV
from vgcjax.battle import state as S
from vgcjax.config import EngineConfig
from vgcjax.core.dex import load_dex
from vgcjax.data import ids
from vgcjax.env import obs as O

CLOSED = EngineConfig(stage="impl", max_turns=40, closed_sheets=True)
OPEN = EngineConfig(stage="impl", max_turns=40)
SP_, IT_, AB_, MV_ = ids.SPECIES.index, ids.ITEMS.index, ids.ABILITIES.index, ids.MOVES.index

OURS = [("charizard", "charizarditey", "blaze", ["protect", "dragonclaw", "earthquake", "swordsdance"]),
        ("whimsicott", "focussash", "prankster", ["protect", "moonblast", "trick", "skillswap"]),
        ("dragonite", "leftovers", "multiscale", ["protect", "dragonclaw", "earthquake", "swordsdance"]),
        ("sinistcha", "sitrusberry", "hospitality", ["protect", "trickroom", "calmmind", "psychic"]),
        ("gengar", "gengarite", "cursedbody", ["protect", "willowisp", "trick", "psychic"]),
        ("kingambit", "lifeorb", "defiant", ["protect", "knockoff", "swordsdance", "earthquake"])]
THEIRS = [("garchomp", "lifeorb", "roughskin", ["earthquake", "dragonclaw", "protect", "swordsdance"]),
          ("incineroar", "sitrusberry", "intimidate", ["fakeout", "knockoff", "partingshot", "protect"]),
          ("gardevoir", "gardevoirite", "synchronize", ["moonblast", "psychic", "protect", "trickroom"]),
          ("rotomwash", "leftovers", "levitate", ["hydropump", "voltswitch", "willowisp", "protect"]),
          ("kingambit", "focussash", "defiant", ["knockoff", "protect", "swordsdance", "earthquake"]),
          ("dragonite", "choicescarf", "multiscale", ["dragonclaw", "earthquake", "protect", "swordsdance"])]


def team():
    rows = [OURS, THEIRS]
    f = lambda fn, dt: jnp.asarray(np.array([[fn(x) for x in side] for side in rows], dt))  # noqa: E731
    return S.Team(species=f(lambda x: SP_(x[0]), np.int16), item=f(lambda x: IT_(x[1]), np.int16),
                  ability=f(lambda x: AB_(x[2]), np.int16), nature=f(lambda x: 0, np.int8),
                  gender=f(lambda x: 0, np.int8), moves=f(lambda x: [MV_(m) for m in x[3]], np.int16),
                  sp=f(lambda x: [2, 0, 0, 32, 0, 32], np.int8))


@pytest.fixture(scope="module")
def dex():
    return load_dex("impl")


def board(dex):
    """Both sides brought sheets 0..3 in order, b = 0 / 1 active and revealed, turn 1."""
    st = INIT.apply_preview(INIT.init(team()), dex, jnp.asarray([0, 0]))
    sd, m = st.sides, st.mons
    st = st.replace(sides=sd.replace(active=jnp.asarray([[0, 1], [0, 1]], sd.active.dtype)),
                    mons=m.replace(is_active=m.is_active.at[:, :2].set(True),
                                   previously_switched_in=m.previously_switched_in.at[:, :2].set(1)))
    return st.replace(meta=st.meta.replace(phase=jnp.asarray(S.MOVE, st.meta.phase.dtype),
                                           turn=jnp.asarray(1, st.meta.turn.dtype)))


def emit(st, kind, actor=-1, target=-1, move=0, v1=0, flags=0):
    return EV.emit(st, True, kind, actor=actor, target=target, move=move, v1=v1, flags=flags)


ae, ie, me = RV.aeff, RV.ieff, (lambda n: ids.MOVE_BASE + MV_(n) - 1)
GARCHOMP, INCIN, GARDE, ROTOM = 4, 5, 6, 7          # opponent refs (side 1, brought b = sheet index here)


def script1(st):
    st = emit(st, EV.EV_TURN, v1=1)
    st = emit(st, EV.EV_ABILITY, INCIN, move=ae("intimidate"), flags=EV.F_BOOST)       # ability
    st = emit(st, EV.EV_ABILITY, GARDE, move=ae("telepathy"))                           # Trace-capable: ignored
    st = emit(st, EV.EV_ACTIVATE, GARDE, move=ae("synchronize"))                         # ability
    st = emit(st, EV.EV_IMMUNE, ROTOM, flags=EV.F_LEVITATE)                              # Levitate
    st = emit(st, EV.EV_ITEM, ROTOM, target=0, move=ie("leftovers"), v1=ae("frisk"), flags=EV.F_FROM_ABILITY)
    st = emit(st, EV.EV_MOVE, GARCHOMP, -1, MV_("earthquake"))                           # move
    st = emit(st, EV.EV_DAMAGE, GARCHOMP, move=ie("lifeorb"), flags=EV.F_FROM)           # item (self)
    st = emit(st, EV.EV_DAMAGE, 0, move=ie("rockyhelmet"), flags=EV.F_FROM)              # [of] holder: ignored
    st = emit(st, EV.EV_DAMAGE, 0, move=ae("roughskin"), flags=EV.F_FROM)                # [of] holder: ignored
    st = emit(st, EV.EV_ABILITY, GARCHOMP, move=ae("intimidate"))                        # illegal for Garchomp
    st = emit(st, EV.EV_MOVE, INCIN, 0, MV_("fakeout"))                                   # move
    st = emit(st, EV.EV_MOVE, INCIN, 0, MV_("trickroom"))                                 # called (same user): no
    st = emit(st, EV.EV_MOVE, 1, INCIN, MV_("trick"))                                     # ours
    st = emit(st, EV.EV_ACTIVATE, 1, move=me("trick"))
    st = emit(st, EV.EV_ITEM, INCIN, move=ie("focussash"), v1=-1)                         # Trick: taints Incineroar
    st = emit(st, EV.EV_ITEM, 1, move=ie("sitrusberry"), v1=-1)
    st = emit(st, EV.EV_ENDITEM, INCIN, move=ie("focussash"))                             # tainted: ignored
    st = emit(st, EV.EV_MOVE, 0, GARDE, MV_("willowisp"))
    st = emit(st, EV.EV_MOVE, GARDE, 0, MV_("willowisp"))                                 # reflection: no
    st = emit(st, EV.EV_ENDITEM, GARCHOMP, move=ie("focussash"))                          # first reveal wins
    st = emit(st, EV.EV_MEGA, GARDE, move=ie("gardevoirite"))                             # the stone
    return st


def test_reducer(dex):
    st = RV.update(script1(board(dex)), dex)
    rv = RV.revealed(st)
    assert not bool(rv.overflow) and int(rv.cursor) == int(st.events.count)
    it, ab, mv = np.asarray(rv.item[1]), np.asarray(rv.ability[1]), np.asarray(rv.moves[1])
    assert list(it) == [IT_("lifeorb"), 0, IT_("gardevoirite"), IT_("leftovers"), 0, 0]
    assert list(ab) == [0, AB_("intimidate"), AB_("synchronize"), AB_("levitate"), 0, 0]
    assert list(mv[0]) == [MV_("earthquake"), 0, 0, 0]
    assert list(mv[1]) == [MV_("fakeout"), 0, 0, 0]
    assert mv[2:].sum() == 0
    tn = np.asarray(rv.taint[1])
    assert tn[1] & RV.T_ITEM and tn[1] & RV.T_GONE and tn[2] & RV.T_ABILITY and tn[0] & RV.T_GONE
    # our side: Whimsicott's Trick, Charizard's Will-O-Wisp
    assert list(np.asarray(rv.moves[0, 1])) == [MV_("trick"), 0, 0, 0]
    assert list(np.asarray(rv.moves[0, 0])) == [MV_("willowisp"), 0, 0, 0]
    # a second update folds nothing new (cursor)
    rv2 = RV.revealed(RV.update(st, dex))
    assert all(np.array_equal(a, b) for a, b in zip(jax.tree_util.tree_leaves(rv), jax.tree_util.tree_leaves(rv2)))


def test_reducer_moves_overflow_and_ring(dex):
    st = board(dex)
    for t, m in enumerate(["earthquake", "dragonclaw", "earthquake", "protect", "swordsdance", "knockoff"]):
        st = emit(st, EV.EV_TURN, v1=t + 1)
        st = emit(st, EV.EV_MOVE, GARCHOMP, 0, MV_(m))
    st = RV.update(st, dex)
    rv = RV.revealed(st)
    assert list(np.asarray(rv.moves[1, 0])) == [MV_(m) for m in ["earthquake", "dragonclaw", "protect", "swordsdance"]]
    assert bool(rv.overflow)                                    # Knock Off would be a fifth move
    st = board(dex)
    for t in range(S.NE + 1):
        st = emit(st, EV.EV_TURN, v1=t + 1)
    assert bool(RV.revealed(RV.update(st, dex)).overflow)         # a record lost to the ring before folding


def _masks():
    return {"slot": jnp.ones((2, 2, 29), bool), "pair_ok": jnp.ones((2, 29, 29), bool),
            "preview": jnp.ones((2, 360), bool)}


def _obs(st, cfg, player=0):
    return jax.tree_util.tree_map(np.asarray, O.observe(st, player, cfg, _masks()))


def _eq(a, b):
    return all(np.array_equal(x, y) for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)))


def _perturb(st, rng):
    """Every hidden field of the opponent's (side 1) sets and brought mons, re-drawn."""
    tm, m = st.team, st.mons
    r = lambda hi, shape, dt: jnp.asarray(rng.integers(1, hi, shape), dt)  # noqa: E731
    tm = tm.replace(item=tm.item.at[1].set(r(len(ids.ITEMS), 6, tm.item.dtype)),
                    ability=tm.ability.at[1].set(r(len(ids.ABILITIES), 6, tm.ability.dtype)),
                    nature=tm.nature.at[1].set(r(25, 6, tm.nature.dtype)),
                    moves=tm.moves.at[1].set(r(len(ids.MOVES), (6, 4), tm.moves.dtype)),
                    sp=tm.sp.at[1].set(r(33, (6, 6), tm.sp.dtype)))
    m = m.replace(item=m.item.at[1].set(r(len(ids.ITEMS), 4, m.item.dtype)),
                  ability=m.ability.at[1].set(r(len(ids.ABILITIES), 4, m.ability.dtype)),
                  can_mega=m.can_mega.at[1].set(~m.can_mega[1]), sp=m.sp.at[1].set(r(33, (4, 6), m.sp.dtype)),
                  stats=m.stats.at[1].add(1), pp=m.pp.at[1].set(0))
    return st.replace(team=tm, mons=m)


def test_closed_obs_no_leak(dex):
    rng = np.random.default_rng(0)
    st0 = board(dex)
    st1 = RV.update(script1(st0), dex)
    for st in (st0, st1):
        base = _obs(st, CLOSED)
        assert base.sheet.shape == (2, 6, 12)
        for _ in range(4):
            assert _eq(_obs(_perturb(st, rng), CLOSED), base)
        # the same perturbations are visible with open sheets, and own-side changes are visible when closed
        assert not _eq(_obs(_perturb(st, rng), OPEN), _obs(st, OPEN))
        m = st.mons
        assert not _eq(_obs(st.replace(mons=m.replace(item=m.item.at[0, 0].set(IT_("leftovers")))), CLOSED), base)
    # everything the closed obs shows of the opponent appeared in a PublicEvent record of the matching kind
    ob = _obs(st1, CLOSED)
    buf = np.asarray(st1.events.buf).astype(int)
    seen_moves = set(buf[buf[:, 1] == EV.EV_MOVE, 4])
    seen_eff = set(buf[:, 4]) | set(buf[:, 5])
    opp = ob.sheet[1]
    for i in range(6):
        if opp[i, 1]:
            assert ids.ITEM_BASE + opp[i, 1] - 1 in seen_eff
        if opp[i, 2]:
            assert ids.ABILITY_BASE + opp[i, 2] - 1 in seen_eff or opp[i, 2] == AB_("levitate")
        for j in range(4):
            if opp[i, 5 + j]:
                assert opp[i, 5 + j] in seen_moves
        assert opp[i, 3] == 0                                     # nature hidden
        known = opp[i, 11]
        assert bool(known & 1) == bool(opp[i, 1]) and bool(known & 2) == bool(opp[i, 2])
    assert (ob.sheet[0, :, 11] == 63).all()
    # brought-mon rows: revealed sheet item (0 after a public loss), revealed ability, can_mega hidden
    rows = {int(r[1]): r for r in ob.mon[1] if r[0]}
    assert rows[0][9] == 0 and rows[0][10] == 0                   # Garchomp: Life Orb seen, then '-enditem' Sash
    assert rows[1][10] == AB_("intimidate") and rows[1][20] == 0


def test_closed_obs_matches_open_for_own_side(dex):
    st = RV.update(script1(board(dex)), dex)
    a, b = _obs(st, CLOSED), _obs(st, OPEN)
    assert np.array_equal(a.sheet[0, :, :11], b.sheet[0]) and np.array_equal(a.own, b.own)
    assert np.array_equal(a.mon[0], b.mon[0]) and np.array_equal(a.events, b.events)
