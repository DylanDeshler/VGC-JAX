"""PS protocol -> PublicEvents records on the client side: a Python port of oracle/lib/protocol.js (reduce) for one
player's view of a battle room, plus the encoding of its string records into the engine's i16 records
(vgcjax/battle/events.py), the inverse of harness/events.py engine_events.

A client sees one line per |split| block: the owner's (exact HP "123/207") for its own mons, the public one
(percentage "60/100y") for the foe's. `hp()` turns an exact HP into the public percentage and colour with PS
Champions' getHealth rule (vgcjax/battle/events.py hp_public), so own-side records equal the public half that
protocol.js reads. Refs are resolved by the caller (`ref_of(ident) -> int`, -1 unknown): the tracker maps
"p2a: Name" to side * 4 + its brought index (arena/policy/tracker.py).

Records keep protocol.js's fields (kind, actor, target, move, v1, v2, flags) plus private keys `_mk` / `_v1k`: the PS
effect prefix ('move' / 'ability' / 'item' / '' bare) of the `move` / `v1` names, which picks the EffectId space in
`encode` (protocol.js drops it). `public(rec)` strips the private keys for comparisons with protocol.js output.
Stdlib only.
"""
from __future__ import annotations

import re

STATS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
IGNORE = {"", "upkeep", "-hint", "teamsize", "start", "gametype", "player", "gen", "tier", "rule", "clearpoke", "poke",
          "teampreview", "j", "l", "win", "tie", "-anim", "uhtmlchange", "uhtml", "t:", "debug", "html", "raw",
          "inactive", "inactiveoff", "hint", "message", "bigerror", "error", "c", "chat", "done", "request",
          "sideupdate"}
# client-only lines protocol.js never sees (the server room adds them; the sim's log does not have them)
CLIENT_ONLY = {"init", "title", "J", "L", "N", "n", "showteam", "split", "sentchoice", "noinit", "deinit", "expire",
               "timer", "notify", "badge", "c:", "unlink", "name", "updatesearch", "tempnotify", "tempnotifyoff",
               "seed", "askreg", "rated", "-message", "bestof", "updatechallenges", "pm", "queryresponse", "usercount",
               "challstr", "updateuser", "formats", "custom", "join", "leave", "chatmsg", "chatmsg-raw", "nametaken",
               "popup", "html", "uhtml", "uhtmlchange", "unrated", "teampreview", "gen", "tier", "rule", "inactive",
               "inactiveoff", "sentchoice"}
F = dict(DRAG=1, MISS=1, NOTARGET=2, SPREAD=4, STILL=8, RECOIL=1, FROM=2, DRAIN=1, LEVITATE=1, OHKO=2, HEAL=1,
         FAILSTATUS=2, UNBOOST=1, FATIGUE=8, FROM_MOVE=1, FROM_ABILITY=2, FROM_ITEM=4, MSG=1, SILENT=2,
         FROM_MOVE_CURE=4, UPKEEP=1, BOOST=1, FAIL_UNBOOST=4, SILENT_SETHP=1)
_EFF = re.compile(r"^(move|ability|item): (.*)$")


def to_id(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def from_effect(s):
    """'[from] move: X' / 'ability: X' / 'item: X' / 'X' -> (kind, id)."""
    m = _EFF.match(s or "")
    return (m.group(1), to_id(m.group(2))) if m else ("", to_id(s))


def public_pct(hp: int, maxhp: int):
    """PS Champions getHealth (vgcjax/battle/events.py hp_public): (pct, colour)."""
    maxhp = max(int(maxhp), 1)
    hp = int(hp)
    pct = max((100 * hp) // maxhp, 1) if hp > 0 else 0
    if pct == 20:
        return pct, 1 if hp * 5 > maxhp else 2
    if pct == 50:
        return pct, 1 if hp * 2 > maxhp else 2
    return pct, 0


def hp(s):
    """'60/100y' -> (60, colour); '0 fnt' -> (0, 0); an exact '123/207 par' (own side) -> its public percentage."""
    t = str(s).split(" ")[0]
    if t == "0":
        return 0, 0
    m = re.match(r"^(\d+)/(\d+)([a-z]?)$", t)
    if not m:
        raise ValueError(f'unparsed HP "{s}"')
    num, den = int(m.group(1)), int(m.group(2))
    if den != 100:
        return public_pct(num, den)
    pct = num
    colour = (1 if m.group(3) == "y" else 2) if pct == 20 else (1 if m.group(3) == "g" else 2) if pct == 50 else 0
    return pct, colour


def condition(s):
    """'123/207 par' -> (hp, maxhp or 100 when public, status id or '', fainted)."""
    toks = str(s).split(" ")
    if toks[0] == "0":
        return 0, 0, "fnt" if "fnt" in toks else "", True
    m = re.match(r"^(\d+)/(\d+)([a-z]?)$", toks[0])
    hp_, mx = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    st = toks[1] if len(toks) > 1 else ""
    return hp_, mx, st, False


def _slot_bit(s):
    m = re.match(r"^p([12])([ab])$", s)
    return 1 << ((int(m.group(1)) - 1) * 2 + (0 if m.group(2) == "a" else 1)) if m else 0


def _num(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        try:
            return float(x)
        except (TypeError, ValueError):
            return 0


def reduce_line(line: str, ref_of, out: list) -> None:
    """Append the records of one protocol line (player view, no |split| marker) to `out` (protocol.js reduce)."""
    if not line or line[0] != "|":
        return
    parts = line.split("|")[1:]
    typ = parts[0]
    tags = [x for x in parts if x.startswith("[")]
    frm = next((x for x in tags if x.startswith("[from]")), "")[7:]

    def tag(name):
        return next((x for x in tags if x.startswith(name)), "")[len(name) + 1:]

    def ev(kind, **o):
        r = dict(kind=kind, actor=-1, target=-1, move="", v1=0, v2=0, flags=0, _mk="", _v1k="")
        r.update(o)
        out.append(r)
        return r

    def p(i):
        return parts[i] if i < len(parts) else None

    if typ in ("switch", "drag"):
        pct, colour = hp(p(3))
        ev("SWITCH", actor=ref_of(p(1)), move=to_id(frm) if typ == "switch" and frm else "", v1=pct, v2=colour,
           flags=F["DRAG"] if typ == "drag" else 0, _mk=from_effect(frm)[0] if frm else "")
    elif typ == "move":
        flags, v1 = 0, 0
        if "[miss]" in tags:
            flags |= F["MISS"]
        if "[notarget]" in tags:
            flags |= F["NOTARGET"]
        if "[still]" in tags:
            flags |= F["STILL"]
        sp = next((x for x in tags if x.startswith("[spread]")), None)
        if sp:
            flags |= F["SPREAD"]
            for s in sp[9:].split(","):
                v1 |= _slot_bit(s.strip())
        ev("MOVE", actor=ref_of(p(1)), target=ref_of(p(3)), move=to_id(p(2)), v1=v1, flags=flags, _mk="move")
    elif typ in ("-damage", "-heal"):
        pct, colour = hp(p(2))
        of = tag("[of]")
        flags, move, mk = 0, "", ""
        if typ == "-damage" and re.match(r"^recoil$", frm, re.I):
            flags = F["RECOIL"]
        elif typ == "-heal" and frm == "drain":
            flags = F["DRAIN"]
        elif frm:
            flags = F["FROM"]
            mk, move = from_effect(frm)
        ev("DAMAGE" if typ == "-damage" else "HEAL", actor=ref_of(p(1)),
           target=ref_of(of) if of and flags != F["FROM"] else -1, move=move, v1=pct, v2=colour, flags=flags, _mk=mk)
    elif typ == "-crit":
        ev("CRIT", actor=ref_of(p(1)))
    elif typ in ("-supereffective", "-resisted"):
        ev("SUPEREFFECTIVE" if typ == "-supereffective" else "RESISTED", actor=ref_of(p(1)), v1=_num(p(2) or 0))
    elif typ == "-immune":
        ik, iid = from_effect(frm)
        what = to_id(p(2)) if p(2) and not p(2).startswith("[") else ""
        ev("IMMUNE", actor=ref_of(p(1)), move=what, v1=iid if ik == "ability" and iid != "levitate" else "",
           flags=F["LEVITATE"] if frm == "ability: Levitate" else F["OHKO"] if "[ohko]" in tags else 0,
           _mk=from_effect(p(2))[0] if what else "", _v1k="ability")
    elif typ == "-miss":
        ev("MISS", actor=ref_of(p(1)), target=ref_of(p(2)))
    elif typ == "-fail":
        why = p(2) if p(2) and not p(2).startswith("[") else ""
        fk, fid = from_effect(frm)
        if why == "unboost":
            stat = STATS.index(p(3)) if p(3) and not p(3).startswith("[") and p(3) in STATS else -1
            ev("FAIL", actor=ref_of(p(1)), v1=fid if fk == "ability" else "", v2=stat, flags=F["FAIL_UNBOOST"],
               _v1k="ability")
        else:
            wk, wid = from_effect(why)
            ev("FAIL", actor=ref_of(p(1)), move=wid if why and why != "heal" else "", v1="",
               flags=F["HEAL"] if why == "heal" else F["FAILSTATUS"] if why else 0, _mk=wk)
    elif typ == "-clearallboost":
        ev("CLEARALLBOOST")
    elif typ == "-clearboost":
        ev("CLEARBOOST", actor=ref_of(p(1)))
    elif typ == "-mega":
        ev("MEGA", actor=ref_of(p(1)), move=to_id(p(3)), _mk="item")
    elif typ == "-formechange":
        k, i = from_effect(frm)
        ev("FORMECHANGE", actor=ref_of(p(1)), v1=to_id(p(2)), move=i, _mk=k)
    elif typ in ("-transform", "-copyboost"):
        k, i = from_effect(frm)
        ev("TRANSFORM" if typ == "-transform" else "COPYBOOST", actor=ref_of(p(1)), target=ref_of(p(2)), move=i, _mk=k)
    elif typ == "swap":
        k, i = from_effect(frm)
        ev("SWAP", actor=ref_of(p(1)), v1=_num(p(2)), move=i, _mk=k)
    elif typ == "detailschange":
        ev("DETAILSCHANGE", actor=ref_of(p(1)), v1=to_id(str(p(2)).split(",")[0]))
    elif typ == "-enditem":
        ev("ENDITEM", actor=ref_of(p(1)), move=to_id(p(2)),
           flags=(1 if "[eat]" in tags else 0) | (2 if "[weaken]" in tags else 0), _mk="item")
    elif typ == "-setboost":
        k, i = from_effect(frm)
        ev("SETBOOST", actor=ref_of(p(1)), v1=STATS.index(p(2)) if p(2) in STATS else -1, v2=_num(p(3)), move=i, _mk=k)
    elif typ == "-block":
        of = tag("[of]")
        k, i = from_effect(p(2))
        ev("BLOCK", actor=ref_of(p(1)), move=i, target=ref_of(of) if of else -1, _mk=k)
    elif typ == "-status":
        k, i = from_effect(frm)
        ev("STATUS", actor=ref_of(p(1)), move=p(2), v1=i if frm else "",
           flags=F["FROM_MOVE"] if k == "move" else F["FROM_ABILITY"] if k == "ability" else F["FROM_ITEM"] if k == "item" else 0,
           _v1k=k)
    elif typ == "-curestatus":
        k, i = from_effect(frm)
        ev("CURESTATUS", actor=ref_of(p(1)), move=p(2), v1=i if frm else "",
           flags=F["FROM_MOVE_CURE"] if frm else F["SILENT"] if "[silent]" in tags else F["MSG"] if "[msg]" in tags else 0,
           _v1k=k)
    elif typ == "cant":
        k, i = from_effect(p(2))
        ev("CANT", actor=ref_of(p(1)), move=i, _mk=k)
    elif typ in ("-boost", "-unboost"):
        ev("BOOST", actor=ref_of(p(1)), v1=STATS.index(p(2)) if p(2) in STATS else -1, v2=_num(p(3)),
           flags=F["UNBOOST"] if typ == "-unboost" else 0)
    elif typ == "faint":
        ev("FAINT", actor=ref_of(p(1)))
    elif typ == "-hitcount":
        ev("HITCOUNT", actor=ref_of(p(1)), v1=_num(p(2)))
    elif typ == "-ohko":
        ev("OHKO")
    elif typ == "-activate":
        k, i = from_effect(p(2))
        ev("ACTIVATE", actor=ref_of(p(1)), move=i, _mk=k)
    elif typ in ("-sidestart", "-sideend"):
        m = re.match(r"^p([12])", p(1) or "")
        k, i = from_effect(p(2))
        ev("SIDESTART" if typ == "-sidestart" else "SIDEEND", actor=int(m.group(1)) - 1 if m else -1, move=i, _mk=k)
    elif typ in ("-fieldstart", "-fieldend"):
        of = tag("[of]")
        k, i = from_effect(p(1))
        ev("FIELDSTART" if typ == "-fieldstart" else "FIELDEND", move=i, target=ref_of(of) if of else -1, _mk=k)
    elif typ == "-ability":
        ev("ABILITY", actor=ref_of(p(1)), move=to_id(p(2)), flags=F["BOOST"] if p(3) == "boost" else 0, _mk="ability")
    elif typ == "-item":
        k, i = from_effect(frm)
        of = tag("[of]")
        ev("ITEM", actor=ref_of(p(1)), target=ref_of(of) if of else -1, move=to_id(p(2)), v1=i if k == "ability" else "",
           flags=F["FROM_ABILITY"] if k == "ability" else 0, _mk="item", _v1k=k if frm else "-")
    elif typ == "-weather":
        k, i = from_effect(frm)
        of = tag("[of]")
        ev("WEATHER", actor=ref_of(of) if of else -1, move="" if p(1) == "none" else to_id(p(1)),
           v1=i if k == "ability" else "",
           flags=(F["UPKEEP"] if "[upkeep]" in tags else 0) | (F["FROM_ABILITY"] if k == "ability" else 0),
           _mk="none" if p(1) == "none" else "", _v1k="ability")
    elif typ == "-singleturn":
        k, i = from_effect(p(2))
        ev("SINGLETURN", actor=ref_of(p(1)), move=i, _mk=k)
    elif typ in ("-start", "-end"):
        k, i = from_effect(frm)
        mk, mi = from_effect(p(2))
        ev("START" if typ == "-start" else "END", actor=ref_of(p(1)), move=mi, v1=i if frm else "",
           flags=F["FATIGUE"] if "[fatigue]" in tags else F["FROM_ABILITY"] if k == "ability" else 0, _mk=mk, _v1k=k)
    elif typ == "-prepare":
        ev("PREPARE", actor=ref_of(p(1)), move=to_id(p(2)), _mk="move")
    elif typ == "-clearnegativeboost":
        ev("CLEARNEGATIVEBOOST", actor=ref_of(p(1)))
    elif typ == "-singlemove":
        k, i = from_effect(p(2))
        ev("SINGLEMOVE", actor=ref_of(p(1)), move=i, _mk=k)
    elif typ == "-fieldactivate":
        k, i = from_effect(p(1))
        ev("FIELDACTIVATE", move=i, _mk=k)
    elif typ == "replace":
        ev("REPLACE", actor=ref_of(p(1)), v1=to_id(str(p(2)).split(",")[0]))
    elif typ == "-sethp":
        pct, colour = hp(p(2))
        k, i = from_effect(frm)
        ev("SETHP", actor=ref_of(p(1)), move=i, v1=pct, v2=colour, flags=F["SILENT_SETHP"] if "[silent]" in tags else 0,
           _mk=k)
    elif typ == "-zbroken":
        ev("ZBROKEN", actor=ref_of(p(1)))
    elif typ == "-mustrecharge":
        ev("MUSTRECHARGE", actor=ref_of(p(1)))
    elif typ == "turn":
        ev("TURN", v1=_num(p(1)))
    elif typ not in IGNORE and typ not in CLIENT_ONLY:
        ev("UNKNOWN", raw=line)


def public_lines(lines):
    """The public half of every |split| block (protocol.js publicLines)."""
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("|split|"):
            out.append(lines[i + 2])
            i += 3
        else:
            out.append(lines[i])
            i += 1
    return out


def player_view(lines, side: str):
    """One player's stream of an omniscient sim log (``side`` 'p1' / 'p2'): its own half of each |split| block."""
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("|split|"):
            out.append(lines[i + 1] if lines[i][7:] == side else lines[i + 2])
            i += 3
        else:
            out.append(lines[i])
            i += 1
    return out


def public(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------------------------- encoding (i16 records)
_SPACES = None


def _spaces():
    global _SPACES
    if _SPACES is None:
        from vgcjax.data import ids
        idx = lambda lst: {x: i for i, x in enumerate(lst)}  # noqa: E731
        _SPACES = dict(ids=ids, move=idx(ids.MOVES), ability=idx(ids.ABILITIES), item=idx(ids.ITEMS),
                       cond=idx(ids.CONDITIONS), species=idx(ids.SPECIES))
    return _SPACES


def effect_id(name: str, prefix: str = "", empty: int = -1) -> int:
    """EffectId (03 §1) of a PS effect name. The space follows PS's printed prefix ('move: ' / 'ability: ' / 'item: ';
    a bare name is a condition when one exists, else a move / ability / item), which is how the engine's emit sites
    mirror PS's effect objects (e.g. '-activate' 'move: Protect' -> the move, '-singleturn' 'Protect' -> the
    condition). Unknown names map to `empty`."""
    if not name:
        return empty
    s = _spaces()
    ids = s["ids"]
    base = dict(move=ids.MOVE_BASE, ability=ids.ABILITY_BASE, item=ids.ITEM_BASE, cond=ids.COND_BASE)
    order = {"move": ("move", "cond", "ability", "item"), "ability": ("ability", "cond", "move", "item"),
             "item": ("item", "cond", "move", "ability")}.get(prefix, ("cond", "move", "ability", "item"))
    for sp in order:
        i = s[sp].get(name, 0)
        if i > 0:
            return base[sp] + i - 1
    return empty


def kind_id(kind: str) -> int:
    from vgcjax.battle import events as EV
    return EV.KINDS.index(kind)


def encode(rec: dict, turn: int):
    """A string record (reduce_line) -> the engine's i16 record [t, kind, actor, target, move, v1, v2, flags]
    (vgcjax/battle/events.py; the inverse of harness/events.py engine_events), or None for UNKNOWN."""
    from vgcjax.battle import events as EV
    s = _spaces()
    kind = rec["kind"]
    if kind == "UNKNOWN":
        return None
    mv, v1, v2 = rec["move"], rec["v1"], rec["v2"]
    if kind in ("START", "END"):
        m = re.match(r"^(perish|stockpile|fallen)(\d)$", mv or "")
        if m:
            mv, v2 = {"perish": "perishsong", "stockpile": "stockpile", "fallen": "supremeoverlord"}[m.group(1)], int(m.group(2))
        elif mv == "typechange":
            mv, v2 = rec["v1"] or "typechange", 1
    if kind == "DAMAGE" and mv == "pokemonmimikyubusted":
        mv = "disguise"
    if kind == "CANT" and mv == "recharge":
        mv = "mustrecharge"
    if kind in EV.EFFECT_KINDS:
        if kind == "WEATHER" and rec.get("_mk") == "none":
            move = -1
        else:
            move = effect_id(mv, rec.get("_mk", ""), empty=0)
    else:
        move = s["move"].get(mv, 0) if mv else 0
    if kind in ("DETAILSCHANGE", "FORMECHANGE", "REPLACE"):
        v1 = s["species"].get(v1, 0) if isinstance(v1, str) else int(v1)
    elif kind == "ITEM":
        k = rec.get("_v1k", "")
        v1 = effect_id(v1, "ability") if k == "ability" else (0 if k in ("-", "") else -1)
    elif kind in ("STATUS", "CURESTATUS", "START", "END", "WEATHER", "IMMUNE", "FAIL"):
        if isinstance(v1, str):
            dflt = 0 if kind in ("CURESTATUS", "IMMUNE", "FAIL") else -1
            v1 = effect_id(v1, rec.get("_v1k", ""), empty=dflt) if v1 else dflt
    if kind in ("STATUS", "CURESTATUS"):
        move = effect_id(rec["move"], "", empty=0)
    v1 = int(v1) if not isinstance(v1, str) else 0
    v2 = int(v2) if not isinstance(v2, str) else 0
    return [int(turn), kind_id(kind), int(rec["actor"]), int(rec["target"]), int(move), v1, v2, int(rec["flags"])]
