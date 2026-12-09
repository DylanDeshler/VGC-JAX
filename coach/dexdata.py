"""Coach game data (no JAX, no numpy): the generated PS exports in data/export/ (tools/datagen/export_dex.js at the
pinned PS, mod champions, format gen9championsvgc2026regmd), the Champions stat formula, PokePaste import / export and
PS packed teams.

Nothing here is hand-typed game data: species / moves / items / abilities / natures / learnsets come from
data/export/{species,moves,items,abilities,natures,legal_pool,megas}.json.
"""
from __future__ import annotations

import functools
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORT = os.path.join(ROOT, "data", "export")
STAT6 = ("hp", "atk", "def", "spa", "spd", "spe")
PASTE_STAT = {"hp": "hp", "atk": "atk", "def": "def", "spa": "spa", "spd": "spd", "spe": "spe"}
SP_MAX, SP_TOTAL = 32, 66


def to_id(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def _load(name):
    with open(os.path.join(EXPORT, name + ".json")) as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def data() -> dict:
    d = dict(species=_load("species"), moves=_load("moves"), items=_load("items"), abilities=_load("abilities"),
             natures=_load("natures"), legal=_load("legal_pool"), megas=_load("megas"))
    d["legal_species"] = d["legal"]["species"]
    return d


def species(sid: str) -> dict:
    return data()["species"].get(to_id(sid)) or {}


def move(mid: str) -> dict:
    return data()["moves"].get(to_id(mid)) or {}


def species_name(sid: str) -> str:
    return species(sid).get("name") or str(sid)


def move_name(mid: str) -> str:
    return move(mid).get("name") or str(mid)


def item_name(iid: str) -> str:
    return (data()["items"].get(to_id(iid)) or {}).get("name") or str(iid)


def ability_name(aid: str) -> str:
    return (data()["abilities"].get(to_id(aid)) or {}).get("name") or str(aid)


def base_species(sid: str) -> str:
    """PS default name of a set without a nickname (sim/team-validator: species.baseSpecies)."""
    return species(sid).get("baseSpecies") or species_name(sid)


def max_pp(mid: str) -> int:
    m = move(mid)
    return int(m.get("champions_maxpp") or m.get("pp") or 0)


# ------------------------------------------------------------------------------------------------------------ stats
def calc_stats(sid: str, sp6, nature: str) -> tuple[int, dict]:
    """(maxhp, {atk, def, spa, spd, spe}) at level 50. PS: data/mods/champions/scripts.ts statModify (the formula of
    vgcjax/core/stats.py calc_stats): HP = base + SP + 75; X = base + SP + 20; nature +/-: trunc(trunc(X*110|90, 16)/100)."""
    base = species(sid).get("baseStats") or {}
    nat = data()["natures"].get(to_id(nature)) or {}
    out = {}
    for i, k in enumerate(STAT6[1:], start=1):
        x = int(base.get(k, 0)) + int(sp6[i]) + 20
        if nat.get("plus") == k:
            x = ((x * 110) & 0xFFFF) // 100
        elif nat.get("minus") == k:
            x = ((x * 90) & 0xFFFF) // 100
        out[k] = x
    return int(base.get("hp", 0)) + int(sp6[0]) + 75, out


def mega_of(sid: str, item: str) -> str:
    """The Mega forme `sid` holding `item` turns into, else ''."""
    sp = species(sid)
    for e in data()["megas"].get(to_id(sp.get("baseSpecies") or sid), []) + data()["megas"].get(to_id(sid), []):
        if e.get("item") == to_id(item):
            return e["mega"]
    return ""


# ------------------------------------------------------------------------------------------------------------ sets
def empty_set() -> dict:
    return dict(name="", species="", item="", ability="", moves=[], nature="serious", evs=[0] * 6, gender="",
                level=50)


_HEAD = re.compile(r"^(?P<a>.*?)(?:\s*\((?P<b>[^()]*)\))?(?:\s*\((?P<g>[MF])\))?\s*(?:@\s*(?P<item>.*))?$")


def parse_paste(text: str) -> tuple[list[dict], list[str]]:
    """PokePaste / PS export text -> (sets, warnings). Stat Points are read from an `SPs:` or `EVs:` line (Champions
    exports carry SPs in the EV slot); values above 32 are taken as classic EVs and converted (floor((ev + 4) / 8),
    warned). Ids are toID'd; `name` keeps a nickname (else the base species)."""
    sets, warns = [], []
    for block in re.split(r"\n\s*\n", (text or "").replace("\r", "").strip()):
        lines = [x.strip() for x in block.split("\n") if x.strip()]
        if not lines:
            continue
        st = empty_set()
        m = _HEAD.match(lines[0])
        a, b, g, item = (m.group("a") or "").strip(), m.group("b"), m.group("g"), m.group("item")
        if b and b not in ("M", "F"):
            st["name"], sp = a, b
        else:
            sp = a
            if b in ("M", "F"):
                g = b
        st["species"] = to_id(sp)
        st["gender"] = g or ""
        st["item"] = to_id(item or "")
        for ln in lines[1:]:
            low = ln.lower()
            if low.startswith("ability:"):
                st["ability"] = to_id(ln.split(":", 1)[1])
            elif low.startswith(("evs:", "sps:", "stat points:")):
                vals = [0] * 6
                for part in ln.split(":", 1)[1].split("/"):
                    mm = re.match(r"\s*(\d+)\s+(\w+)", part)
                    if mm and mm.group(2).lower() in PASTE_STAT:
                        vals[STAT6.index(PASTE_STAT[mm.group(2).lower()])] = int(mm.group(1))
                if max(vals) > SP_MAX:
                    warns.append(f"{sp}: EV-style values converted to Stat Points")
                    vals = [min(SP_MAX, (v + 4) // 8) for v in vals]
                st["evs"] = vals
            elif low.endswith(" nature"):
                st["nature"] = to_id(ln[:-7])
            elif low.startswith("level:"):
                st["level"] = int(re.sub(r"\D", "", ln) or 50)
            elif ln.startswith(("-", "~")):
                mv = to_id(ln[1:].split("/")[0])
                if mv:
                    st["moves"].append(mv)
        if not species(st["species"]):
            warns.append(f"unknown species {sp!r}")
        if not st["name"]:
            st["name"] = base_species(st["species"])
        sets.append(st)
    return sets, warns


def export_paste(sets: list[dict]) -> str:
    out = []
    for st in sets:
        sp = species_name(st["species"])
        head = f"{st['name']} ({sp})" if st.get("name") and st["name"] != base_species(st["species"]) else sp
        if st.get("gender"):
            head += f" ({st['gender']})"
        if st.get("item"):
            head += f" @ {item_name(st['item'])}"
        lines = [head, f"Ability: {ability_name(st['ability'])}", "Level: 50"]
        evs = " / ".join(f"{v} {k.upper() if k == 'hp' else {'atk': 'Atk', 'def': 'Def', 'spa': 'SpA', 'spd': 'SpD', 'spe': 'Spe'}[k]}"
                         for k, v in zip(STAT6, st["evs"]) if v)
        if evs:
            lines.append(f"EVs: {evs}")
        lines.append(f"{(data()['natures'].get(st['nature']) or {}).get('name', st['nature'].title())} Nature")
        lines += [f"- {move_name(m)}" for m in st["moves"]]
        out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def validate_sets(sets: list[dict]) -> list[str]:
    """Cheap legality checks against the format's legal pool (data/export/legal_pool.json)."""
    d = data()
    errs = []
    if len(sets) != 6:
        errs.append(f"a team has 6 Pokemon ({len(sets)} given)")
    seen_sp, seen_it = set(), set()
    for st in sets:
        sp = d["legal_species"].get(st["species"])
        nm = species_name(st["species"])
        if not sp:
            errs.append(f"{nm}: not legal in the format")
            continue
        learn = set(sp.get("learnable") or [])
        for mv in st["moves"]:
            if mv not in learn:
                errs.append(f"{nm}: cannot learn {move_name(mv)}")
        if not 1 <= len(st["moves"]) <= 4:
            errs.append(f"{nm}: 1-4 moves")
        abil = {a["id"] for a in sp.get("abilities", [])}
        if st["ability"] not in abil:
            errs.append(f"{nm}: ability {ability_name(st['ability'])} not possible")
        if st["item"] and st["item"] not in d["legal"]["items"]:
            errs.append(f"{nm}: item {item_name(st['item'])} not legal")
        if max(st["evs"]) > SP_MAX or sum(st["evs"]) > SP_TOTAL:
            errs.append(f"{nm}: Stat Points exceed 32 per stat / 66 total")
        base = sp.get("baseSpecies") or nm
        if base in seen_sp:
            errs.append(f"species clause: two {base}")
        seen_sp.add(base)
        if st["item"]:
            if st["item"] in seen_it:
                errs.append(f"item clause: two {item_name(st['item'])}")
            seen_it.add(st["item"])
    return errs


def pack(sets: list[dict]) -> str:
    """PS packed team (sim/teams.ts pack) with display names, as arena/policy/tracker.py unpack_team reads it."""
    out = []
    for st in sets:
        sp = species_name(st["species"])
        name = st.get("name") or base_species(st["species"])
        evs = ",".join("" if not v else str(v) for v in st["evs"])
        evs = "" if not evs.strip(",") else evs
        out.append("|".join([name, "" if name == sp else sp, item_name(st["item"]) if st["item"] else "",
                             ability_name(st["ability"]), ",".join(move_name(m) for m in st["moves"]),
                             (data()["natures"].get(st["nature"]) or {}).get("name", st["nature"]), evs,
                             st.get("gender", ""), "", "", "50", ""]))
    return "]".join(out)


def unpack(packed: str) -> list[dict]:
    from arena.policy.tracker import unpack_team
    out = []
    for x in unpack_team(packed):
        st = empty_set()
        st.update(name=x["name"], species=x["species"], item=x["item"], ability=x["ability"], moves=x["moves"],
                  nature=x["nature"], evs=list(x["evs"]), gender=x["gender"])
        out.append(st)
    return out


# ------------------------------------------------------------------------------------------------------------ client
@functools.lru_cache(maxsize=1)
def client_dex() -> dict:
    """The compact dex the coach web UI reads (/api/dex): legal species (name, types, abilities, learnset, base stats,
    Mega formes), every legal move (name, type, category, target, priority, basePower, maxpp, hint flags), legal items
    and abilities, natures."""
    d = data()
    sp_out = {}
    for sid, sp in d["legal_species"].items():
        full = d["species"].get(sid, {})
        megas = [e["mega"] for e in d["megas"].get(sid, [])]
        sp_out[sid] = dict(name=sp["name"], types=sp.get("types", []), abilities=[a["id"] for a in sp.get("abilities", [])],
                           learn=sp.get("learnable", []), base=full.get("baseSpecies") or sp["name"],
                           stats=sp.get("baseStats") or full.get("baseStats"), megas=megas)
    for sid in d["legal"].get("battleFormes", {}):
        full = d["species"].get(sid)
        if full and sid not in sp_out:
            sp_out[sid] = dict(name=full["name"], types=full.get("types", []),
                               abilities=[to_id(a) for a in (full.get("abilities") or {}).values()], learn=[],
                               base=full.get("baseSpecies"), stats=full.get("baseStats"), megas=[], battle_forme=True)
    mv_out = {}
    for mid in d["legal"]["moves"]:
        m = d["moves"].get(mid)
        if not m:
            continue
        sec = m.get("secondary") or {}
        hints = []
        if m.get("selfSwitch"):
            hints.append("selfswitch")
        if (sec.get("volatileStatus") == "flinch"):
            hints.append("flinch")
        if m.get("status") or sec.get("status"):
            hints.append("status:" + (m.get("status") or sec.get("status")))
        if m.get("weather"):
            hints.append("weather:" + to_id(m["weather"]))
        if m.get("terrain"):
            hints.append("terrain:" + to_id(m["terrain"]))
        if m.get("boosts") or m.get("self", {}).get("boosts") if isinstance(m.get("self"), dict) else m.get("boosts"):
            hints.append("boosts")
        if m.get("stallingMove") or mid in ("protect", "detect", "spikyshield", "kingsshield", "banefulbunker",
                                            "silktrap", "burningbulwark", "obstruct"):
            hints.append("protect")
        if m.get("flags", {}).get("charge"):
            hints.append("charge")
        if m.get("flags", {}).get("recharge"):
            hints.append("recharge")
        if m.get("multihit"):
            hints.append("multihit")
        mv_out[mid] = dict(name=m["name"], type=m.get("type"), cat=m.get("category"), target=m.get("target"),
                           prio=m.get("priority", 0), bp=m.get("basePower", 0), pp=max_pp(mid), hints=hints,
                           boosts=m.get("boosts") or None, self_boosts=(m.get("self") or {}).get("boosts") if isinstance(m.get("self"), dict) else None,
                           drain=bool(m.get("drain")), recoil=bool(m.get("recoil")), heal=bool(m.get("heal")))
    items = {i: (d["items"].get(i) or {}).get("name", i) for i in d["legal"]["items"]}
    abil = {a: v.get("name", a) for a, v in d["legal"]["abilities"].items()}
    nat = {k: dict(name=v["name"], plus=v.get("plus"), minus=v.get("minus")) for k, v in d["natures"].items()}
    return dict(species=sp_out, moves=mv_out, items=items, abilities=abil, natures=nat, format=d["legal"]["formatId"])
