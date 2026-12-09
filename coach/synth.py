"""Synthesised PS requests for the user's side, from the user's own sets and the battle's protocol.

The arena tracker (arena/policy/tracker.py) rebuilds the policy's observation from one player's protocol view plus
the |request| JSON PS sends that player at each decision. A Showdown replay or a hand-entered battle has no requests,
so `OwnSide` replays the protocol for the user's side and writes the request PS would have sent (sim/side.ts
getRequestData, sim/pokemon.ts getMoveRequestData / getMoves): exact stats from the sets (Champions formula), HP
(exact when the transcript carries it; else estimated from the public percentage), status, current item / ability,
forme, the side.pokemon order (PS swaps two positions on every switch-in: sim/battle.ts switchIn), PP left (one per
use plus Pressure), Mega availability and the move locks / disabled flags visible from the protocol (Choice items,
Encore, Taunt, Disable, Torment, Assault Vest, Gigaton Hammer / Blood Moon, Throat Chop, Heal Block, recharge, charge
turns, Struggle), and trapping (visible trapping effects, plus a possible trapping ability of an active foe: PS shows
it as maybeTrapped, which the masks treat as trapped). tests/unit/test_coach.py checks the synthesised requests
against PS's real ones on oracle battles.
"""
from __future__ import annotations

import re

from coach import dexdata as DX

LOCK_ITEMS = {"choiceband", "choicespecs", "choicescarf"}
CANT_TWICE = {"gigatonhammer", "bloodmoon"}
TRAP_MOVES_ACTIVATE = {"trapped"}                        # -activate|X|trapped (Mean Look, Block, Spirit Shackle...)
PARTIAL = {"bind", "wrap", "firespin", "whirlpool", "sandtomb", "clamp", "infestation", "magmastorm", "snaptrap",
           "thundercage"}
NO_SWITCH_START = {"ingrain", "noretreat", "octolock"}
TRAP_ABILITIES = {"shadowtag", "arenatrap", "magnetpull"}


def _id(s):
    return DX.to_id(s)


def _eff(s: str) -> str:
    """'move: Taunt' / 'ability: X' / 'Taunt' -> 'taunt'."""
    s = str(s or "")
    return _id(s.split(":", 1)[1] if ":" in s else s)


def hp_from_pct(pct: int, maxhp: int) -> int:
    """An exact HP consistent with PS's public percentage (sim/side.ts getHealth: ceil(100 * hp / maxhp), 1 for any
    HP left that rounds to 0): the middle of the HP values that print as `pct`."""
    if pct <= 0:
        return 0
    cands = [h for h in range(1, maxhp + 1) if max(1, -(-100 * h // maxhp)) == pct]
    if not cands:
        return max(1, round(pct * maxhp / 100))
    return cands[len(cands) // 2]


class Mon:
    def __init__(self, sheet: int, st: dict, name: str, details: str):
        self.sheet, self.set, self.name, self.details = sheet, st, name, details
        self.species = st["species"]
        self.maxhp, self.stats = DX.calc_stats(self.species, st["evs"], st["nature"])
        self.hp = self.maxhp
        self.status = ""
        self.fainted = False
        self.item = st["item"]
        self.ability = st["ability"]
        self.base_ability = st["ability"]
        self.moves = list(st["moves"])
        self.pp = [DX.max_pp(m) for m in self.moves]
        self.active = False
        self.commanding = False
        self.reset_volatiles()

    def reset_volatiles(self):
        self.choice = ""            # choice-locked move
        self.last_move = ""
        self.vol = set()            # taunt, encore, torment, healblock, throatchop, trapped, partial, ingrain ...
        self.encore = ""
        self.disabled = ""
        self.locked = ""            # recharge / charge / lockedmove
        self.prepared = ""
        self.active_turns = 0
        self.move_actions = 0

    def condition(self) -> str:
        if self.fainted or self.hp <= 0:
            return "0 fnt"
        return f"{self.hp}/{self.maxhp}" + (f" {self.status}" if self.status else "")


class OwnSide:
    """The user's side of one battle, fed the transcript's protocol lines; `request(kind)` at a decision."""

    def __init__(self, side: str, sets: list[dict], brought: list[int], hp_exact: bool = True):
        self.side = side
        self.sid = 0 if side == "p1" else 1
        self.foe = "p2" if side == "p1" else "p1"
        self.sets = sets
        self.brought = list(brought)
        self.hp_exact = hp_exact
        self.poke_details = {}                   # sheet -> |poke| details
        self.mons: list[Mon] = []                # brought order
        self.pos: list[int] = [0, 1, 2, 3]       # PS position j -> brought index b
        self.names: dict[str, int] = {}
        self.slot = [-1, -1]                     # active slot -> b
        self.mega_used = False
        self.foe_active: dict[int, dict] = {}     # slot -> {species, ability (revealed id or '')}
        self.foe_pressure = set()
        self.started = False
        self.npoke = 0

    # ------------------------------------------------------------------ setup
    def _sheet_of_species(self, sp: str) -> int:
        sp = _id(sp)
        for i, st in enumerate(self.sets):
            if st["species"] == sp:
                return i
        for i, st in enumerate(self.sets):
            if sp.startswith(st["species"]) or st["species"].startswith(sp):
                return i
        return -1

    def _ensure_mons(self):
        if self.mons:
            return
        for sheet in self.brought:
            st = self.sets[sheet]
            det = self.poke_details.get(sheet) or f"{DX.species_name(st['species'])}, L50" + (f", {st['gender']}" if st.get("gender") else "")
            self.mons.append(Mon(sheet, st, st.get("name") or DX.base_species(st["species"]), det))
        for b, m in enumerate(self.mons):
            self.names[m.name] = b

    def _own(self, ident: str):
        if not ident.startswith(self.side):
            return None, -1
        m = re.match(r"^p[12]([ab])?: (.*)$", ident)
        if not m:
            return None, -1
        k = "ab".index(m.group(1)) if m.group(1) else -1
        b = self.names.get(m.group(2))
        if k >= 0 and self.slot[k] >= 0 and (b is None or (b != self.slot[k]
                                                           and self.mons[self.slot[k]].set["ability"] == "illusion")):
            b = self.slot[k]        # a disguised own Zoroark is named after its disguise: the slot's real mon
        return (self.mons[b] if b is not None else None), k

    # ------------------------------------------------------------------ protocol
    def feed(self, line: str):
        if not line.startswith("|"):
            return
        parts = line.split("|")[1:]
        typ = parts[0]
        tags = [x for x in parts if x.startswith("[")]
        if typ == "poke" and parts[1] == self.side:
            sheet = self._sheet_of_species(parts[2].split(",")[0])
            if sheet >= 0:
                self.poke_details[sheet] = parts[2]
            return
        if typ in ("switch", "drag", "replace") and parts[1].startswith(self.foe):
            k = "ab".index(parts[1][2]) if parts[1][2] in "ab" else 0
            sp = _id(parts[2].split(",")[0])
            prev = self.foe_active.get(k)
            if typ == "replace" and prev:
                prev["species"] = sp
                prev["ability"] = ""
            else:
                self.foe_active[k] = dict(species=sp, ability="", name=parts[1].split(": ", 1)[1])
            return
        if typ == "faint" and parts[1].startswith(self.foe):
            k = "ab".index(parts[1][2]) if parts[1][2] in "ab" else 0
            self.foe_active.pop(k, None)
            return
        if parts[1:] and parts[1].startswith(self.foe) and typ in ("-ability",) and len(parts) > 2:
            k = "ab".index(parts[1][2]) if len(parts[1]) > 2 and parts[1][2] in "ab" else -1
            if k in self.foe_active:
                self.foe_active[k]["ability"] = _id(parts[2])
            if _id(parts[2]) == "pressure":
                self.foe_pressure.add(parts[1].split(": ", 1)[1])
            return
        if typ == "detailschange" and parts[1].startswith(self.foe):
            k = "ab".index(parts[1][2]) if parts[1][2] in "ab" else 0
            if k in self.foe_active:
                self.foe_active[k]["species"] = _id(parts[2].split(",")[0])
                self.foe_active[k]["ability"] = ""
            return
        if typ == "replace" and parts[1].startswith(self.side):
            k = "ab".index(parts[1][2])
            sheet = self._sheet_of_species(parts[2].split(",")[0])
            nb = next((i for i, m in enumerate(self.mons) if m.sheet == sheet), None)
            ob = self.slot[k]
            if nb is not None and ob >= 0 and nb != ob:
                src, dst = self.mons[ob], self.mons[nb]
                dst.hp, dst.status, dst.active = src.hp if not self.hp_exact else dst.hp, src.status, True
                src.active = False
                i, j = self.pos.index(nb), self.pos.index(ob)
                self.pos[i], self.pos[j] = self.pos[j], self.pos[i]
                self.slot[k] = nb
            return
        if typ in ("switch", "drag") and parts[1].startswith(self.side):
            self._ensure_mons()
            k = "ab".index(parts[1][2])
            name = parts[1].split(": ", 1)[1]
            b = self.names.get(name)
            if b is None:
                sheet = self._sheet_of_species(parts[2].split(",")[0])
                b = next((i for i, m in enumerate(self.mons) if m.sheet == sheet), None)
                if b is None:
                    return
                self.names[name] = b
                self.mons[b].name = name
            b = self._illusion_target(b, k, parts[3])
            old = self.slot[k]
            if old >= 0 and old != b:
                om = self.mons[old]
                om.active = False
                om.reset_volatiles()
                om.ability = om.base_ability
                if om.fainted:
                    om.status = ""
                i, j = self.pos.index(b), self.pos.index(old)
                self.pos[i], self.pos[j] = self.pos[j], self.pos[i]
            elif old < 0 and self.started:
                i, j = self.pos.index(b), k
                self.pos[i], self.pos[j] = self.pos[j], self.pos[i]
            self.slot[k] = b
            mon = self.mons[b]
            mon.active = True
            mon.reset_volatiles()
            mon.ability = mon.base_ability
            if self._sheet_of_species(parts[2].split(",")[0]) == mon.sheet:     # not a disguise
                mon.details = parts[2]
            self._hp(mon, parts[3])
            return
        if typ == "start":
            self.started = True
            self._ensure_mons()
            return
        if typ == "turn":
            for m in self.mons:
                if m.active:
                    m.active_turns += 1
                if m.locked == "recharge-used":
                    m.locked = ""
            return
        if typ == "upkeep":
            return
        if typ == "-mega" and parts[1].startswith(self.side):
            self.mega_used = True
            return
        mon, k = self._own(parts[1]) if len(parts) > 1 else (None, -1)
        if mon is None:
            if typ == "move" and len(parts) > 3 and parts[1].startswith(self.foe):
                pass
            return
        if typ in ("-damage", "-heal", "-sethp"):
            self._hp(mon, parts[2])
        elif typ == "faint":
            mon.fainted, mon.hp = True, 0
            at, ma = mon.active_turns, mon.move_actions
            if "commanded" in mon.vol:
                for m in self.mons:
                    m.commanding = False
            mon.reset_volatiles()
            mon.active_turns, mon.move_actions = at, ma
        elif typ == "-status":
            mon.status = parts[2]
        elif typ == "-curestatus":
            mon.status = ""
        elif typ == "-cureteam":
            for m in self.mons:
                m.status = ""
        elif typ == "detailschange":
            sp = _id(parts[2].split(",")[0])
            mon.species = sp
            mon.details = parts[2]
            spd = DX.species(sp)
            mx, mon.stats = DX.calc_stats(sp, mon.set["evs"], mon.set["nature"])
            ab = (spd.get("abilities") or {}).get("0")
            if ab:
                mon.ability = mon.base_ability = _id(ab)
        elif typ == "-formechange":
            pass
        elif typ == "-anim":
            if mon.prepared and _id(parts[2]) == mon.prepared:     # charged at once (sun, Power Herb)
                mon.prepared = mon.locked = ""
        elif typ == "-enditem":
            mon.item = ""
            if mon.choice:
                mon.choice = ""
        elif typ == "-item":
            mon.choice = ""
            mon.item = _id(parts[2])
        elif typ == "-ability":
            frm = next((t for t in tags if t.startswith("[from]")), "")
            if frm and _eff(frm[6:]) in ("skillswap", "roleplay", "entrainment", "doodle", "worryseed", "simplebeam", "trace"):
                mon.ability = _id(parts[2])
        elif typ == "-transform":
            pass
        elif typ == "move":
            mid = _id(parts[2])
            frm = next((t for t in tags if t.startswith("[from]")), "")
            if frm and "lockedmove" not in frm:
                return
            if not frm:
                mon.move_actions += 1
            if mon.prepared == mid:
                mon.prepared = ""
                mon.locked = ""
            if not frm and mid in mon.moves:
                j = mon.moves.index(mid)
                mon.pp[j] = max(0, mon.pp[j] - 1 - self._pressure(parts, tags))
            if not frm and mon.item in LOCK_ITEMS and mid in mon.moves:
                mon.choice = mon.choice or mid
            if mon.ability == "gorillatactics" and not frm and mid in mon.moves:
                mon.choice = mon.choice or mid
            mon.last_move = mid
        elif typ == "-prepare":
            mon.prepared = _id(parts[2])
            mon.locked = mon.prepared
        elif typ == "-mustrecharge":
            mon.locked = "recharge"
        elif typ == "cant":
            mon.move_actions += 1
            if _eff(parts[2]) == "recharge":
                mon.locked = ""
            if mon.prepared:
                mon.prepared = mon.locked = ""
        elif typ == "-start":
            e = _eff(parts[2])
            if e == "encore":
                mon.encore = mon.last_move
            elif e == "disable":
                mon.disabled = _id(parts[3]) if len(parts) > 3 and not parts[3].startswith("[") else mon.last_move
            elif e in ("taunt", "torment", "healblock", "throatchop") or e in NO_SWITCH_START:
                mon.vol.add(e)
        elif typ == "-end":
            e = _eff(parts[2])
            if e == "encore":
                mon.encore = ""
            elif e == "disable":
                mon.disabled = ""
            elif e in PARTIAL or "[partiallytrapped]" in tags:
                mon.vol.discard("partial")
            else:
                mon.vol.discard(e)
        elif typ == "-activate":
            e = _eff(parts[2])
            if e == "trapped":
                mon.vol.add("trapped")
            elif e == "commander":
                mon.commanding = True
                of = next((x[5:].strip() for x in tags if x.startswith("[of]")), "")
                other, _ = self._own(of)
                if other is not None:
                    other.vol.add("commanded")
            elif e in PARTIAL:
                mon.vol.add("partial")

    def _illusion_target(self, b: int, k: int, cond: str) -> int:
        """Under Illusion the switch line names the disguise but carries the Zoroark's own exact HP / max HP (PS
        Pokemon.getHealth), which picks it out (player view only; a spectator log cannot tell until |replace|)."""
        a, _, mx = str(cond).split(" ")[0].partition("/")
        mx = int(re.sub(r"\D", "", mx) or 0)
        if not self.hp_exact or not mx or mx == 100:
            return b
        mon = self.mons[b]
        other = self.slot[1 - k]
        if mon.maxhp == mx and not (b == other and not mon.fainted):
            return b
        for bb, m in enumerate(self.mons):
            if bb != b and m.set["ability"] == "illusion" and not m.fainted and bb != other and m.maxhp == mx:
                return bb
        return b

    def _hp(self, mon: Mon, text: str):
        text = str(text)
        toks = text.split(" ")
        if toks[0] == "0" or text.endswith("fnt"):
            mon.hp = 0
            return
        a, _, b = toks[0].partition("/")
        if not b:
            return
        hp, mx = int(a), int(re.sub(r"\D", "", b) or 0)
        if mx == 100 and (not self.hp_exact or mon.maxhp != 100):
            mon.hp = hp_from_pct(hp, mon.maxhp)
        else:
            mon.hp = hp
        if len(toks) > 1:
            mon.status = "" if toks[1] == "fnt" else toks[1]
        else:
            mon.status = ""

    def _pressure(self, parts, tags) -> int:
        """PS battle-actions.ts useMove: one extra PP per foe target with Pressure (shown)."""
        if any(t.startswith("[notarget]") for t in tags):
            return 0
        spread = next((t for t in tags if t.startswith("[spread]")), "")
        if spread:
            slots = [x.strip() for x in spread[8:].split(",") if x.strip().startswith(self.foe)]
            names = [self.foe_active.get("ab".index(x[2]), {}).get("name") for x in slots if len(x) > 2 and x[2] in "ab"]
        else:
            tgt = parts[3] if len(parts) > 3 else ""
            names = [tgt.split(": ", 1)[1]] if tgt.startswith(self.foe) and ": " in tgt else []
        return sum(1 for n in names if n in self.foe_pressure)

    # ------------------------------------------------------------------ requests
    def _trapped(self, mon: Mon) -> bool:
        if mon.item == "shedshell":
            return False
        types = DX.species(mon.species).get("types", [])
        ghost = "Ghost" in types
        if "commanded" in mon.vol or mon.commanding:
            return True
        if mon.vol & ({"trapped", "partial"} | NO_SWITCH_START) and not (ghost and mon.vol & {"trapped", "partial"} and not mon.vol & NO_SWITCH_START):
            return True
        for f in self.foe_active.values():
            sp = DX.species(f["species"])
            possible = {_id(a) for a in (sp.get("abilities") or {}).values()}
            if f["ability"]:
                possible = {f["ability"]}
            for ab in possible & TRAP_ABILITIES:
                if ab == "shadowtag" and not ghost and mon.ability != "shadowtag":
                    return True
                if ab == "arenatrap" and not ghost and "Flying" not in types and mon.ability != "levitate" and mon.item != "airballoon":
                    return True
                if ab == "magnetpull" and "Steel" in types and not ghost:
                    return True
        return False

    def _move_data(self, mon: Mon, k: int) -> dict:
        if mon.locked == "recharge":
            return {"moves": [{"move": "Recharge", "id": "recharge"}], "trapped": True}
        if mon.locked and mon.locked in mon.moves:
            return {"moves": [{"move": DX.move_name(mon.locked), "id": mon.locked}], "trapped": True}
        moves = []
        for j, mid in enumerate(mon.moves):
            md = DX.move(mid)
            dis = mon.pp[j] <= 0
            cat = md.get("category")
            if mon.choice and mid != mon.choice and (mon.item in LOCK_ITEMS or mon.ability == "gorillatactics"):
                dis = True
            if mon.encore and mid != mon.encore:
                dis = True
            if mon.disabled == mid:
                dis = True
            if "taunt" in mon.vol and cat == "Status":
                dis = True
            if mon.item == "assaultvest" and cat == "Status" and mid != "mefirst":
                dis = True
            if "torment" in mon.vol and mid == mon.last_move:
                dis = True
            if mid in ("fakeout", "firstimpression") and mon.move_actions > 0:   # PS: activeMoveActions
                dis = True
            if mid in CANT_TWICE and mon.last_move == mid:
                dis = True
            if "throatchop" in mon.vol and md.get("flags", {}).get("sound"):
                dis = True
            if "healblock" in mon.vol and md.get("flags", {}).get("heal"):
                dis = True
            target = md.get("target", "normal")
            if mid == "curse":
                target = "normal" if "Ghost" in DX.species(mon.species).get("types", []) else "self"
            moves.append({"move": md.get("name", mid), "id": mid, "pp": mon.pp[j], "maxpp": DX.max_pp(mid),
                          "target": target, "disabled": dis})
        if not any(not m["disabled"] for m in moves):
            moves = [{"move": "Struggle", "id": "struggle", "target": "randomNormal", "disabled": False}]
        out = {"moves": moves}
        if not self.mega_used and DX.mega_of(mon.species, mon.item) and not str(DX.species(mon.species).get("forme", "")).startswith("Mega"):
            out["canMegaEvo"] = True
        if not mon.fainted and self.bench() and self._trapped(mon):     # shown only when a switch is possible
            out["trapped"] = True
        return out

    def _side_json(self, preview=False):
        if preview:
            mons = []
            for i, st in enumerate(self.sets):
                mx, stats = DX.calc_stats(st["species"], st["evs"], st["nature"])
                name = st.get("name") or DX.base_species(st["species"])
                det = self.poke_details.get(i) or f"{DX.species_name(st['species'])}, L50"
                mons.append({"ident": f"{self.side}: {name}", "details": det, "condition": f"{mx}/{mx}",
                             "active": False, "stats": stats, "moves": list(st["moves"]), "baseAbility": st["ability"],
                             "item": st["item"], "ability": st["ability"]})
            return {"name": self.side, "id": self.side, "pokemon": mons}
        self._ensure_mons()
        mons = []
        for b in self.pos:
            m = self.mons[b]
            mons.append({"ident": f"{self.side}: {m.name}", "details": m.details, "condition": m.condition(),
                         "active": m.active, "stats": dict(m.stats), "moves": list(m.moves),
                         "baseAbility": m.base_ability, "item": m.item, "ability": m.ability,
                         "commanding": m.commanding, "reviving": False, "_sheet": m.sheet})
        return {"name": self.side, "id": self.side, "pokemon": mons}

    def request(self, kind: str, force=None) -> dict:
        """kind: 'preview' | 'move' | 'switch' (force: [bool, bool] slots to replace)."""
        if kind == "preview":
            return {"teamPreview": True, "maxChosenTeamSize": 4, "side": self._side_json(True)}
        if kind == "switch":
            return {"forceSwitch": list(force), "side": self._side_json(), "noCancel": True}
        side = self._side_json()
        active = []
        for k in range(2):
            b = self.pos[k]
            active.append(self._move_data(self.mons[b], k))
        return {"active": active, "side": side}

    # ------------------------------------------------------------------ helpers for the transcript
    def bench(self) -> list[int]:
        return [b for b in range(len(self.mons)) if not self.mons[b].active and not self.mons[b].fainted]

    def brought_of_pos(self) -> list[int]:
        return list(self.pos)
