"""The coach's battle transcript: one battle from the user's side, in Showdown protocol, plus the user's sets.

Every input route (Showdown replay, manual entry, later screen-recording OCR) produces a Transcript; the editor
reviews it; analysis consumes it. JSON (saved under the battles folder, schema version 1):

  version, id, title, created, updated
  source        'showdown' | 'manual' | 'ocr' (+ source_ref: replay id / url)
  format        'bo1' | 'bo3'   (bo3: open team sheets; the opponent's sheet may be given in opp_sheet)
  side          'p1' | 'p2'     the user's side in `lines`
  players       [p1 name, p2 name]
  team          the user's six sets (dexdata.empty_set dicts: species, item, ability, moves, nature, evs = SPs, ...)
  brought       the user's four brought sheet indices in team order (leads first)
  opp_species   the opponent's six previewed species (ids, preview order)
  opp_sheet     null or six sets of the opponent's open team sheet (no SPs)
  hp_exact      whether the user's own HP in `lines` is exact (player view / manual) or a public percentage (replay)
  lines         PS protocol lines from the user's view (header with |poke| lines, |teampreview|, |start|, the turns,
                |win|); `decisions()` finds the user's decision points in it
  choices       {decision key: [slot choice, slot choice]} what the user did: {kind: 'move', move, target ('p2a' /
                'p2b' / 'p1a' / 'p1b' / null), mega} | {kind: 'switch', sheet} | {kind: 'pass'} | {kind: 'unknown',
                why}; preview: {kind: 'team', order: [4 sheet indices]}. Showdown imports infer them (`infer_choices`);
                manual entry records them.
  manual        manual-entry UI state (coach/manual.py turn inputs), so a turn can be re-opened and edited
  notes

Decision keys: '0:preview', '<turn>:move', '<turn>:switch:<n>' (n-th forced switch of that turn).
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid

from coach import dexdata as DX

VERSION = 1
SELF_SWITCH_ITEMS = {"ejectbutton", "ejectpack"}
SELF_SWITCH_ABILITIES = {"emergencyexit", "wimpout"}


def new(**kw) -> dict:
    t = dict(version=VERSION, id=uuid.uuid4().hex[:12], title="", created=time.time(), updated=time.time(),
             source="manual", source_ref="", format="bo1", side="p1", players=["me", "opponent"], team=[], brought=[],
             opp_species=[], opp_sheet=None, hp_exact=True, lines=[], choices={}, manual=None, notes="")
    t.update(kw)
    return t


def self_switch_moves() -> set:
    return {mid for mid, m in DX.data()["moves"].items() if m.get("selfSwitch")}


def _slot(ident: str) -> int:
    m = re.match(r"^p[12]([ab])", ident or "")
    return "ab".index(m.group(1)) if m else -1


def decisions(t: dict) -> list[dict]:
    """The user's decision points in t['lines']: [{key, phase, turn, cut, force}], cut = number of lines fed before
    the request (PS sends the battle update before the requests), force = forced-switch slots.

    preview: after |teampreview|. move: after each |turn|. switch: before the first replacement |switch| line of the
    user after its active fainted (end of turn, before |turn|; one decision for both slots), or before the |switch|
    that follows a self-switch move / Eject Button / Eject Pack / Emergency Exit of the user's mon in that slot."""
    side = t["side"]
    sw_moves = self_switch_moves()
    out = []
    lines = t["lines"]
    turn = 0
    fainted = [False, False]          # user's slot k: its mon fainted and was not replaced yet
    pending = [False, False]          # user's slot k: self-switch pending
    active_names = ["", ""]
    nsw = {}
    ended = False
    i = 0
    n_faint = 0
    while i < len(lines):
        ln = lines[i]
        parts = ln.split("|")[1:] if ln.startswith("|") else [""]
        typ = parts[0]
        if typ == "teampreview":
            out.append(dict(key="0:preview", phase="preview", turn=0, cut=i + 1, force=None))
        elif typ == "turn":
            turn = int(parts[1])
            pending = [False, False]
            if not ended:
                out.append(dict(key=f"{turn}:move", phase="move", turn=turn, cut=i + 1, force=None))
        elif typ in ("win", "tie"):
            ended = True
        elif typ == "faint" and parts[1].startswith(side):
            k = _slot(parts[1])
            if k >= 0:
                fainted[k] = True
                pending[k] = False
                n_faint += 1
        elif typ == "move" and parts[1].startswith(side):
            k = _slot(parts[1])
            frm = any(x.startswith("[from]") for x in parts)
            if k >= 0 and DX.to_id(parts[2]) in sw_moves and not frm:
                pending[k] = True
            elif k >= 0:
                pending[k] = False
        elif typ == "-enditem" and parts[1].startswith(side) and DX.to_id(parts[2]) in SELF_SWITCH_ITEMS:
            k = _slot(parts[1])
            if k >= 0 and not any("[from]" in x and "stealeat" in x for x in parts):
                pending[k] = True
        elif typ == "-activate" and parts[1].startswith(side) and DX.to_id(parts[2].split(":")[-1]) in SELF_SWITCH_ABILITIES:
            k = _slot(parts[1])
            if k >= 0:
                pending[k] = True
        elif typ in ("-fail", "-miss", "-immune") and parts[1].startswith(side):
            pass
        elif typ == "switch" and parts[1].startswith(side):
            k = _slot(parts[1])
            if k >= 0 and turn > 0 and (fainted[k] or pending[k]):
                force = [False, False]
                if fainted[k]:
                    force = [fainted[0], fainted[1]]
                else:
                    force[k] = True
                n = nsw.get(turn, 0)
                nsw[turn] = n + 1
                cut = i
                if fainted[k]:            # simultaneous end-of-turn replacements: the request precedes them all
                    while cut > 0 and lines[cut - 1].startswith("|switch|") and "[from]" not in lines[cut - 1]:
                        cut -= 1
                out.append(dict(key=f"{turn}:switch:{n}", phase="switch", turn=turn, cut=cut, force=force))
                was_faint = fainted[k]
                fainted[k] = pending[k] = False
                j = i + 1
                while j < len(lines) and was_faint:      # the other slot's replacement in the same decision
                    pj = lines[j].split("|")[1:] if lines[j].startswith("|") else [""]
                    if pj[0] in ("turn", "move", "upkeep", "win", "tie"):
                        break
                    if pj[0] == "switch" and pj[1].startswith(side) and fainted[max(_slot(pj[1]), 0)]:
                        fainted[_slot(pj[1])] = False
                    j += 1
                i += 1
                continue
            if k >= 0:
                fainted[k] = False
                pending[k] = False
        i += 1
    return out


# ------------------------------------------------------------------------------------------------ choice inference
def _turn_span(lines, d, all_dec):
    """Lines that resolve decision d: from its cut to the next decision's cut (or the end)."""
    nxt = [x["cut"] for x in all_dec if x["cut"] > d["cut"]]
    return lines[d["cut"]: (min(nxt) if nxt else len(lines))]


def infer_choices(t: dict) -> dict:
    """What the user chose at each decision, read back from the protocol (a Showdown replay has no choices).
    A slot whose action left no trace (fainted first, flinched, asleep, fully paralysed) is {kind: 'unknown'}."""
    side = t["side"]
    decs = decisions(t)
    names = {}             # protocol name -> sheet index (user side)
    team = t["team"]

    def sheet_of(details, ident=""):
        nm = ident.split(": ", 1)[1] if ": " in ident else ""
        sp = DX.to_id(details.split(",")[0])
        for test in (lambda st: nm and st.get("name") == nm,
                     lambda st: st["species"] == sp or sp.startswith(st["species"]) or st["species"].startswith(sp),
                     lambda st: DX.base_species(st["species"]) == DX.base_species(sp)):
            for i, st in enumerate(team):
                if test(st):
                    return i
        return -1

    out = {}
    lines = t["lines"]
    active = ["", ""]
    pos = 0
    for d in decs:
        # follow switches up to the cut, to know who is active at the decision
        for ln in lines[pos:d["cut"]]:
            p = ln.split("|")[1:] if ln.startswith("|") else [""]
            if p[0] in ("switch", "drag") and p[1].startswith(side):
                names[p[1].split(": ", 1)[1]] = sheet_of(p[2], p[1])
                active[_slot(p[1])] = p[1].split(": ", 1)[1]
        pos = d["cut"]
        span = _turn_span(lines, d, decs)
        if d["phase"] == "preview":
            leads, rest = [], []
            for ln in lines[d["cut"]:]:
                p = ln.split("|")[1:] if ln.startswith("|") else [""]
                if p[0] in ("switch", "drag") and p[1].startswith(side):
                    s = sheet_of(p[2], p[1])
                    if s >= 0 and s not in leads + rest:
                        (leads if len(leads) < 2 and _slot(p[1]) == len(leads) else rest).append(s)
            order = list(t.get("brought") or [])
            if len(order) != 4:
                order = (leads + [s for s in rest if s not in leads])[:4]
                order += [i for i in range(6) if i not in order][: 4 - len(order)]
            out[d["key"]] = {"kind": "team", "order": order}
            continue
        if d["phase"] == "switch":
            sl = []
            seen = 0
            for k in range(2):
                if not d["force"][k]:
                    sl.append({"kind": "pass"})
                    continue
                c = {"kind": "pass"}
                for ln in span:
                    p = ln.split("|")[1:] if ln.startswith("|") else [""]
                    if p[0] == "switch" and p[1].startswith(side) and _slot(p[1]) == k:
                        c = {"kind": "switch", "sheet": sheet_of(p[2], p[1])}
                        break
                sl.append(c)
                seen += 1
            out[d["key"]] = sl
            continue
        sl = [None, None]
        mega = [False, False]
        for ln in span:
            p = ln.split("|")[1:] if ln.startswith("|") else [""]
            if not p[0] or len(p) < 2:
                continue
            if not p[1].startswith(side):
                continue
            k = _slot(p[1])
            if k < 0:
                continue
            nm = p[1].split(": ", 1)[1] if ": " in p[1] else ""
            if p[0] == "-mega":
                mega[k] = True
            elif p[0] == "switch" and sl[k] is None:
                sl[k] = {"kind": "switch", "sheet": sheet_of(p[2], p[1])}
            elif p[0] == "move" and sl[k] is None and nm == active[k] and not any(x.startswith("[from]") for x in p[3:]):
                tgt = p[3] if len(p) > 3 and re.match(r"^p[12][ab]", p[3] or "") else None
                mv = DX.move(p[2])
                if mv.get("target") not in ("normal", "any", "adjacentFoe", "adjacentAlly", "adjacentAllyOrSelf"):
                    tgt = None
                sl[k] = {"kind": "move", "move": DX.to_id(p[2]), "target": tgt[:3] if tgt else None, "mega": False}
            elif p[0] == "-start" and sl[k] is None and nm == active[k] and DX.to_id(p[2].split(":")[-1]) == "encore":
                sl[k] = {"kind": "unknown", "why": "encored before moving"}
            elif p[0] == "cant" and sl[k] is None and nm == active[k]:
                sl[k] = {"kind": "unknown", "why": DX.to_id(p[2].split(":")[-1])}
        for k in range(2):
            if sl[k] is None:
                sl[k] = {"kind": "unknown", "why": "no action shown"}
            if sl[k]["kind"] == "move":
                sl[k]["mega"] = mega[k]
        out[d["key"]] = sl
    return out


# ------------------------------------------------------------------------------------------------ choice -> PS string
def choice_string(slots, req: dict, brought_of_pos=None) -> str | None:
    """Slot choices -> a PS choice string for `req` (None if a slot is unknown / not representable)."""
    if req.get("teamPreview"):
        return None
    mons = req["side"]["pokemon"]
    out = []
    for k, c in enumerate(slots):
        kind = c.get("kind")
        if kind == "pass":
            out.append("pass")
        elif kind == "switch":
            j = next((j for j, pm in enumerate(mons) if not pm.get("active") and _sheet_match(pm, c, req)), None)
            if j is None:
                return None
            out.append(f"switch {j + 1}")
        elif kind == "move":
            act = (req.get("active") or [{}, {}])[k]
            ms = act.get("moves") or []
            idx = next((i for i, m in enumerate(ms) if m.get("id") == c["move"]), None)
            if idx is None:
                if len(ms) == 1:          # locked (charge / recharge / struggle): the forced move
                    idx = 0
                else:
                    return None
            tgt = ms[idx].get("target")
            s = f"move {idx + 1}"
            if tgt in ("normal", "any", "adjacentFoe", "adjacentAlly", "adjacentAllyOrSelf"):
                own = req["side"]["id"]
                ct = c.get("target")
                if ct and ct[:2] != own:
                    s += f" {'ab'.index(ct[2]) + 1}"
                elif ct and ct[:2] == own:
                    s += f" -{'ab'.index(ct[2]) + 1}"
                else:
                    s += " 1"
            if c.get("mega"):
                s += " mega"
            out.append(s)
        else:
            return None
    return ", ".join(out)


def _sheet_match(pm, c, req):
    return pm.get("_sheet") == c.get("sheet")


# ------------------------------------------------------------------------------------------------ storage
class Store:
    """Saved battles as JSON files under one folder (gitignored)."""

    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _path(self, bid: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", bid or ""):
            raise ValueError("bad battle id")
        return os.path.join(self.root, f"{bid}.json")

    def list(self) -> list[dict]:
        out = []
        for fn in sorted(os.listdir(self.root)):
            if fn.endswith(".json") and not fn.endswith(".analysis.json"):
                try:
                    t = json.load(open(os.path.join(self.root, fn)))
                except (OSError, ValueError):
                    continue
                out.append(dict(id=t["id"], title=t.get("title") or t["id"], source=t.get("source"),
                                format=t.get("format"), updated=t.get("updated"), players=t.get("players"),
                                turns=sum(1 for x in t.get("lines", []) if x.startswith("|turn|")),
                                result=next((x.split("|")[2] for x in t.get("lines", []) if x.startswith("|win|")), "")))
        return sorted(out, key=lambda x: -(x["updated"] or 0))

    def load(self, bid: str) -> dict:
        with open(self._path(bid)) as f:
            return json.load(f)

    def save(self, t: dict) -> dict:
        t["updated"] = time.time()
        p = self._path(t["id"])
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(t, f, indent=1)
        os.replace(tmp, p)
        return t

    def delete(self, bid: str):
        for p in (self._path(bid), self._path(bid)[:-5] + ".analysis.json"):
            if os.path.exists(p):
                os.remove(p)

    def analysis_path(self, bid: str) -> str:
        return self._path(bid)[:-5] + ".analysis.json"
