"""Oracle battles (arena/tools/gen_views.js: the pinned PS's omniscient logs, real requests and choices) -> coach
transcripts plus the ground truth the coach must reproduce. Used by tests/unit/test_coach.py and coach/tools.

    t, truth = transcript_from_view(battle, p, view="player" | "spectator")
    truth: [{key, cut, request, choice}] for every decision where side p had a (non-wait) request, in order; cut =
    lines of t['lines'] the side had seen when the request arrived.
"""
from __future__ import annotations

import re

from arena.policy import protocol as P
from coach import dexdata as DX
from coach import transcript as TR

NOISE = ("|uhtml", "|uhtmlchange", "|t:|", "|j|", "|c|", "|raw|", "|inactive", "|html|")


def _clean(lines):
    return [x for x in lines if x and not x.startswith(NOISE) and x != "|"]


def sets_of(team_sets) -> list[dict]:
    out = []
    for x in team_sets:
        st = DX.empty_set()
        st.update(species=x["species"], item=x["item"], ability=x["ability"], moves=list(x["moves"]),
                  nature=x["nature"], evs=list(x["evs"]), gender=x.get("gender", ""))
        st["name"] = DX.base_species(x["species"])
        out.append(st)
    return out


def _names(packed: str):
    from arena.policy.tracker import unpack_team
    return [x["name"] for x in unpack_team(packed)]


def transcript_from_view(b: dict, p: int, view: str = "player"):
    side = ("p1", "p2")[p]
    team = sets_of(b["team_sets"][p])
    for st, nm in zip(team, _names(b["teams"][p])):
        st["name"] = DX.base_species(st["species"]) if nm == DX.species_name(st["species"]) else nm
    filt = (lambda ls: P.player_view(ls, side)) if view == "player" else P.public_lines
    lines, truth = [], []
    brought = []
    for d in b["decisions"]:
        lines += _clean(filt(d["log"]))
        req = d["requests"][p]
        ch = d["choices"][p]
        if req is None or req.get("wait"):
            continue
        if req.get("teamPreview"):
            brought = [int(c) - 1 for c in ch.split()[1]][:4]
            key = "0:preview"
        elif req.get("forceSwitch"):
            key = "switch"
        else:
            key = f"{d['turn']}:move"
        truth.append(dict(key=key, cut=len(lines), request=req, choice=ch, turn=d["turn"], k=d["k"]))
    lines += _clean(filt(b["tail"]["log"]))
    opp = []
    for ln in lines:
        if ln.startswith(f"|poke|{('p2', 'p1')[p]}|"):
            opp.append(DX.to_id(ln.split("|")[3].split(",")[0]))
    t = TR.new(source="oracle", side=side, players=["p1", "p2"], team=team, brought=brought, opp_species=opp,
               hp_exact=view == "player", lines=lines, title=f"oracle {b['seed'][:24]} {side} {view}")
    return t, truth


def choice_slots_from_ps(choice: str, req: dict, brought_sheets: list[int], side: str) -> list[dict]:
    """A PS choice string the oracle sent -> the transcript's slot choices (for checking choice inference)."""
    mons = req["side"]["pokemon"]
    out = []
    for k, c in enumerate([x.strip() for x in choice.split(",")]):
        toks = c.split()
        if toks[0] in ("pass", "skip"):
            out.append({"kind": "pass"})
        elif toks[0] == "switch":
            pm = mons[int(toks[1]) - 1]
            sp = DX.to_id(pm["details"].split(",")[0])
            out.append({"kind": "switch", "species": sp})
        elif toks[0] == "move":
            act = req["active"][k]
            mv = act["moves"][int(toks[1]) - 1]
            tgt = None
            if len(toks) > 2 and re.fullmatch(r"-?\d", toks[2]):
                n = int(toks[2])
                foe = "p2" if side == "p1" else "p1"
                tgt = f"{foe}{'ab'[n - 1]}" if n > 0 else f"{side}{'ab'[-n - 1]}"
            out.append({"kind": "move", "move": mv["id"], "target": tgt, "mega": toks[-1] == "mega"})
    return out
