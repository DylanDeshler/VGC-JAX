"""Rollout belief glue (vgcjax/agent/tracker.py) pieces that need no damage calculator: the event scan's filters
(clean hit, board changes, multi-hit, speed eligibility) and the public board (no hidden opponent data survives).
The end-to-end check with the calculator is scripts/agent/check_tracker.py."""
import numpy as np
import pytest

from tests.unit.test_revealed import GARCHOMP, INCIN, MV_, IT_, _perturb, board, emit
from vgcjax.agent import belief as BL
from vgcjax.agent import tracker as TR
from vgcjax.battle import events as EV
from vgcjax.battle import revealed as RV
from vgcjax.battle import state as S
from vgcjax.core.dex import load_dex

US0, US1 = 0, 1


@pytest.fixture(scope="module")
def dex():
    return load_dex("impl")


def scan(dex, st0, lines):
    st = st0.replace(events=st0.events.replace(step_start=st0.events.count))
    for ln in lines:
        st = emit(st, *ln)
    recs, valid = EV.new_this_step(st)
    c = TR.scan_events(st0, recs, valid, 0, dex, n_taken=2, n_dealt=2)
    return {k: np.asarray(v) for k, v in c.items()}


def test_clean_hits(dex):
    st0 = board(dex)
    eq, dc = MV_("earthquake"), MV_("dragonclaw")
    # opponent hits us (crit), we hit the opponent: one taken, one dealt observation
    c = scan(dex, st0, [(EV.EV_MOVE, GARCHOMP, US0, dc), (EV.EV_CRIT, US0), (EV.EV_DAMAGE, US0, -1, 0, 60),
                        (EV.EV_MOVE, US1, GARCHOMP, dc), (EV.EV_DAMAGE, GARCHOMP, -1, 0, 70)])
    assert c["tk"][0].tolist()[:6] == [1, GARCHOMP, US0, dc, 1, 0] and c["tk"][1, 0] == 0
    assert c["dl"][0].tolist()[:6] == [1, GARCHOMP, US1, dc, 0, 0] and c["dl"][0, 7:].tolist() == [100, 70]
    # a Focus Sash line between MOVE and DAMAGE, or a boost earlier in the step, drops the hit
    c = scan(dex, st0, [(EV.EV_MOVE, GARCHOMP, US0, dc), (EV.EV_ENDITEM, US0, -1, RV.ieff("focussash")),
                        (EV.EV_DAMAGE, US0, -1, 0, 1)])
    assert c["tk"][:, 0].sum() == 0
    c = scan(dex, st0, [(EV.EV_BOOST, INCIN, -1, 0, 0, 0), (EV.EV_MOVE, GARCHOMP, US0, dc), (EV.EV_DAMAGE, US0, -1, 0, 50)])
    assert c["tk"][:, 0].sum() == 0
    # two DAMAGE lines on one target from one MOVE (multi-hit / Parental Bond): dropped; the other target stays
    c = scan(dex, st0, [(EV.EV_MOVE, GARCHOMP, -1, eq), (EV.EV_DAMAGE, US0, -1, 0, 80), (EV.EV_DAMAGE, US1, -1, 0, 80),
                        (EV.EV_DAMAGE, US0, -1, 0, 60)])
    live = c["tk"][c["tk"][:, 0] == 1]
    assert live[:, 2].tolist() == [US1]
    # a recoil / [from] DAMAGE line is not a hit
    c = scan(dex, st0, [(EV.EV_MOVE, GARCHOMP, US0, dc), (EV.EV_DAMAGE, US0, -1, RV.ieff("lifeorb"), 90, EV.F_FROM)])
    assert c["tk"][:, 0].sum() == 0
    # our attacker took damage earlier in the step: no dealt observation (pinch abilities / HP-based power)
    c = scan(dex, st0, [(EV.EV_MOVE, GARCHOMP, US0, dc), (EV.EV_DAMAGE, US0, -1, 0, 60),
                        (EV.EV_MOVE, US0, GARCHOMP, dc), (EV.EV_DAMAGE, GARCHOMP, -1, 0, 70)])
    assert c["dl"][:, 0].sum() == 0 and c["tk"][0, 0] == 1


def test_speed_eligibility(dex):
    st0 = board(dex)
    dc, sd = MV_("dragonclaw"), MV_("swordsdance")
    c = scan(dex, st0, [(EV.EV_MOVE, US0, GARCHOMP, dc), (EV.EV_MOVE, GARCHOMP, US0, dc), (EV.EV_MOVE, INCIN, US0, sd)])
    m = c["mvr"]
    assert m[:3, 1].tolist() == [US0, GARCHOMP, INCIN] and m[:3, 4].tolist() == [1, 1, 0]   # status move: no
    assert not c["speed_bad"]
    c = scan(dex, st0, [(EV.EV_ACTIVATE, US0, -1, RV.ieff("quickclaw")), (EV.EV_MOVE, US0, GARCHOMP, dc)])
    assert c["speed_bad"]
    c = scan(dex, st0, [(EV.EV_MOVE, US0, GARCHOMP, MV_("afteryou")), (EV.EV_MOVE, GARCHOMP, US0, dc)])
    assert c["speed_bad"]
    # after a board change (a boost) a mover is not eligible
    c = scan(dex, st0, [(EV.EV_MOVE, US0, GARCHOMP, dc), (EV.EV_BOOST, US0, -1, 0, 4, 1), (EV.EV_MOVE, GARCHOMP, US0, dc)])
    assert c["mvr"][:2, 4].tolist() == [1, 0]


def test_public_board_hides_opponent_sets(dex):
    pz = np.load("data/priors/set_priors_bo1.npz")
    pri = BL.load_priors("data/priors/set_priors_bo1.npz")
    st = board(dex)
    if not all(pz["skel_n"][int(s)] > 0 for s in np.asarray(st.team.species[1])):
        pytest.skip("a test species has no prior skeletons")
    b = BL.init(pri, st.team.species[1])
    rng = np.random.default_rng(1)
    pb = TR.public_board(st, b, pri, dex, 0)
    st2 = _perturb(st, rng)
    pb2 = TR.public_board(st2, b, pri, dex, 0)
    fields = ("item", "ability", "base_ability", "stats", "maxhp", "sp", "nature", "move_ids", "pp", "maxpp",
              "item_state", "last_item")
    for f in fields:
        assert np.array_equal(np.asarray(getattr(pb.mons, f))[1], np.asarray(getattr(pb2.mons, f))[1]), f
    for f in ("item", "ability", "nature", "moves", "sp"):
        assert np.array_equal(np.asarray(getattr(pb.team, f))[1], np.asarray(getattr(pb2.team, f))[1]), f
    # our side is untouched
    for f in fields:
        assert np.array_equal(np.asarray(getattr(pb.mons, f))[0], np.asarray(getattr(st.mons, f))[0]), f
    # a revealed item wins over the MAP skeleton; a public item loss empties the held item
    rv = RV.revealed(st)
    rv = rv.replace(item=rv.item.at[1, 0].set(IT_("choicescarf")), taint=rv.taint.at[1, 1].set(RV.T_GONE))
    st3 = st.replace(events=st.events.replace(rev=S.pack_revealed(rv)))
    pb3 = TR.public_board(st3, b, pri, dex, 0)
    assert int(pb3.mons.item[1, 0]) == IT_("choicescarf") and int(pb3.mons.item[1, 1]) == 0
