"""Transcript -> the user's decision points as the policy saw them in training.

The arena tracker (arena/policy/tracker.py) is fed the transcript's protocol from the user's view, and at each
decision point the request coach/synth.py rebuilds; the tracker's State (numpy, public information only) and
request masks are what observe() reads. Opponent forced switches the user only waits through become 'wait' points:
the Bo1 belief steps there as well (training runs belief_step at every decision state, wait included), but the
policy is not asked.

    pts = build(t)        # [Point] in protocol order (decisions and waits); host data only, nothing compiled except
                          # the tracker's reveal fold
"""
from __future__ import annotations

import dataclasses

import numpy as np

from arena.policy import masks as MK
from arena.policy.tracker import Tracker
from coach import dexdata as DX
from coach import synth as SY
from coach import transcript as TR
from vgcjax.interop import ps_choice as PC

NA = 29


@dataclasses.dataclass
class Point:
    key: str
    phase: str                    # preview / move / switch / wait
    turn: int
    cut: int
    request: dict
    state: object = None          # numpy engine State (tracker.state())
    mk_both: dict = None
    mk_side: dict = None
    board_index: int = -1         # index into the tracker boards chain (Bo1 belief) after this point
    choice: list | dict | None = None
    choice_str: str | None = None
    action: int | None = None     # joint action (move / switch) or preview index of the user's actual choice
    labels: dict = None           # slot action labels {slot: {a: label}} for this request
    view: dict = None             # board view for the UI
    log_end: int = 0


def opponent_side(t) -> str:
    return "p2" if t["side"] == "p1" else "p1"


def _with_showteam(t) -> list[str]:
    """Lines with the opponent's open team sheet as a |showteam| line (Bo3 / OTS), placed before |start|."""
    lines = list(t["lines"])
    if t.get("format") == "bo3" and t.get("opp_sheet"):
        packed = DX.pack(t["opp_sheet"])
        st = next((i for i, x in enumerate(lines) if x.startswith("|start")), len(lines))
        lines.insert(st, f"|showteam|{opponent_side(t)}|{packed}")
    return lines


def canonical_brought(t) -> list[int]:
    """The user's brought order: the leads in slot order (from the first switch lines), then the bench ascending."""
    b = list(t.get("brought") or [])
    return b


def wait_points(t, own_cuts: set) -> list[dict]:
    """Opponent forced-switch decision points the user had no decision at (a 'wait' request for the user)."""
    o = dict(t, side=opponent_side(t))
    return [d for d in TR.decisions(o) if d["phase"] == "switch" and d["cut"] not in own_cuts]


def build(t: dict, keep_boards: bool = True, upto: int | None = None) -> tuple[list[Point], Tracker]:
    """Feed the transcript through OwnSide + Tracker; one Point per user decision / wait in protocol order."""
    lines = _with_showteam(t)
    shift = len(lines) - len(t["lines"])
    st_line = next((i for i, x in enumerate(t["lines"]) if x.startswith("|start")), len(t["lines"]))
    own = SY.OwnSide(t["side"], t["team"], t["brought"], hp_exact=bool(t.get("hp_exact", True)))
    trk = Tracker(t["side"], DX.pack(t["team"]), closed_sheets=t.get("format", "bo1") != "bo3" or not t.get("opp_sheet"))
    trk.keep_boards = keep_boards and trk.closed
    decs = TR.decisions(t)
    choices = t.get("choices") or {}
    pts = [dict(d, wait=False) for d in decs]
    pts += [dict(d, wait=True, key=f"wait:{d['key']}") for d in wait_points(t, {d["cut"] for d in decs})]
    pts.sort(key=lambda d: (d["cut"], d["wait"]))
    out = []
    pos = 0

    def adj(c):                     # cut in t['lines'] -> index in `lines` (|showteam| inserted before |start|)
        return c + (shift if c > st_line else 0)

    for d in pts:
        if upto is not None and d["cut"] > upto:
            break
        cut = adj(d["cut"])
        for ln in lines[pos:cut]:
            own.feed(ln)
            trk.feed(ln)
        pos = cut
        if d["wait"]:
            req = {"wait": True, "side": own._side_json()}
            trk.on_request(req)
            out.append(Point(key=d["key"], phase="wait", turn=d["turn"], cut=d["cut"], request=req,
                             board_index=len(trk.boards) - 1 if trk.keep_boards else -1))
            continue
        req = own.request(d["phase"], d.get("force"))
        trk.on_request(req)
        mk_both, mk_side = trk.masks()
        p = Point(key=d["key"], phase=d["phase"], turn=d["turn"], cut=d["cut"], request=req, state=trk.state(),
                  mk_both=mk_both, mk_side=mk_side, board_index=len(trk.boards) - 1 if trk.keep_boards else -1)
        p.choice = choices.get(d["key"])
        p.labels = labels_for(req, trk, d["phase"])
        p.action, p.choice_str = user_action(p, trk)
        p.view = view_of(trk, req)
        out.append(p)
    return out, trk


# ------------------------------------------------------------------------------------------------ choices / labels
def preview_index(order: list[int]) -> int:
    """User's brought order -> the canonical preview action (leads ascending, bench ascending: the policy's mask)."""
    o = sorted(order[:2]) + sorted(order[2:4])
    return PC.PREVIEW_INDEX[tuple(o)]


def user_action(p: Point, trk) -> tuple[int | None, str | None]:
    c = p.choice
    if c is None:
        return None, None
    if p.phase == "preview":
        if isinstance(c, dict) and len(c.get("order") or []) == 4:
            return preview_index(c["order"]), "team " + "".join(str(i + 1) for i in c["order"])
        return None, None
    s = TR.choice_string(c, p.request)
    if s is None:
        return None, None
    try:
        a = PC.parse_choice(s, p.request, trk.brought_of_pos(), p.phase)
    except (AssertionError, IndexError, ValueError, KeyError):
        return None, s
    legal = MK.joint_legal(p.mk_side)
    if not legal[a]:
        return None, s
    return int(a), s


def _foe_names(trk) -> list[str]:
    o = trk.o
    out = []
    for k in range(2):
        b = trk.active[o][k]
        out.append(DX.species_name(trk._I.ids.SPECIES[trk.mons[o][b].species]) if b >= 0 and b < len(trk.mons[o]) else "")
    return out


def labels_for(req: dict, trk, phase: str) -> dict:
    """{'slot': [{a: label} for slot 0, 1]} readable labels of every slot action legal under this request."""
    if phase == "preview":
        return {}
    foes = _foe_names(trk)
    side = req["side"]
    mons = side["pokemon"]
    pos = trk.brought_of_pos()
    out = []
    for k in range(2):
        lab = {28: "pass"}
        for j, b in enumerate(pos[:len(mons)]):
            lab[24 + b] = "switch to " + DX.species_name(mons[j]["details"].split(",")[0])
        act = (req.get("active") or [None, None])[k] if phase == "move" and k < len(req.get("active") or []) else None
        if act:
            own_name = DX.species_name(mons[k]["details"].split(",")[0]) if k < len(mons) else ""
            ally = DX.species_name(mons[1 - k]["details"].split(",")[0]) if 1 - k < len(mons) else "ally"
            for m, mv in enumerate(act.get("moves") or []):
                tt = mv.get("target")
                name = mv.get("move") or DX.move_name(mv.get("id"))
                for t in range(3):
                    if tt in ("normal", "any", "adjacentFoe", "adjacentAlly", "adjacentAllyOrSelf"):
                        if tt == "adjacentAllyOrSelf":
                            tgt = own_name if t == 0 else ally
                        else:
                            tgt = (foes[t] or ("foe " + "ab"[t])) if t < 2 else f"ally {ally}"
                    else:
                        tgt = {"allAdjacentFoes": "both foes", "allAdjacent": "all adjacent", "self": "self",
                               "allySide": "own side", "foeSide": "foe side", "all": "field", "allies": "allies",
                               "randomNormal": "random foe"}.get(tt, "")
                    for mega in (0, 1):
                        lab[6 * m + 2 * t + mega] = ("Mega + " if mega else "") + name + (f" -> {tgt}" if tgt else "")
        out.append(lab)
    return {"slot": out}


# ------------------------------------------------------------------------------------------------ board view
def view_of(trk, req) -> dict:
    """The board as the user saw it (the replay viewer's view format: train/dash/replay.py boards[].views)."""
    I = trk._I
    ids = I.ids
    rv = trk.revealed() if trk.closed else None
    sides = []
    for s in range(2):
        mons = []
        for b, m in enumerate(trk.mons[s][:4]):
            slot = trk.active[s].index(b) if b in trk.active[s] else -1
            sp = ids.SPECIES[m.species] if 0 <= m.species < len(ids.SPECIES) else ""
            own = s == trk.p
            if own:
                item, ability = ids.ITEMS[m.item] if m.item else "", ids.ABILITIES[m.ability] if m.ability else ""
                ik = ak = True
                hp_pct = round(100 * m.hp / m.maxhp) if m.maxhp else 0
                hp, mx = m.hp, m.maxhp
            else:
                sh = m.sheet
                it = int(trk.team["item"][s, sh]) if not trk.closed else (int(rv["item"][s, sh]) if rv is not None and sh >= 0 else 0)
                ab = int(trk.team["ability"][s, sh]) if not trk.closed else (int(rv["ability"][s, sh]) if rv is not None and sh >= 0 else 0)
                item = ids.ITEMS[it] if it > 0 else ""
                ability = ids.ABILITIES[ab] if ab > 0 else ""
                ik, ak = bool(item), bool(ability)
                hp_pct = (m.hp // 10) if m.maxhp == 1000 else (round(100 * m.hp / m.maxhp) if m.maxhp else 100)
                hp, mx = None, None
            mons.append(dict(b=b, sheet=m.sheet, species=sp, slot=slot, hp_pct=0 if m.fainted else hp_pct, hp=hp,
                             maxhp=mx, status=ids.CONDITIONS[m.status] if m.status else "", fainted=bool(m.fainted),
                             boosts={k: v for k, v in zip(("atk", "def", "spa", "spd", "spe", "accuracy", "evasion"),
                                                          m.boosts) if v},
                             item=item, ability=ability, item_known=ik, ability_known=ak, volatiles=[]))
        conds = [dict(id=ids.CONDITIONS[c], turns=trk.counter(c, el, (s, c))) for c, el in trk.side_cond[s].items()]
        sides.append(dict(left=trk.pokemon_left[s], fainted=trk.total_fainted[s], mega_used=bool(trk.mega_used[s]),
                          conditions=conds, mons=mons, unseen=max(0, 4 - len(trk.mons[s])) if s != trk.p else 0))
    f = dict(weather=ids.CONDITIONS[trk.weather] if trk.weather else "",
             weather_turns=trk.counter(trk.weather, trk.weather_el, "w") if trk.weather else 0,
             terrain=ids.CONDITIONS[trk.terrain] if trk.terrain else "",
             terrain_turns=trk.counter(trk.terrain, trk.terrain_el, "t") if trk.terrain else 0,
             pseudo=[dict(id=ids.CONDITIONS[c], turns=max(int(I.cond_duration[c]) - el, 0)) for c, el in trk.pw.items()])
    return dict(field=f, sides=sides, turn=trk.turn, p=trk.p)


def legal_count(mk_side) -> int:
    return int(np.sum(MK.joint_legal(mk_side)))
