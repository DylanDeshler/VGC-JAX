"""Client-side battle tracker: one player's view of a PS battle room -> the engine State fields env/obs.py reads.

A live client never sees PS's omniscient battle (vgcjax/battle/snapshot.py from_ps_snapshot needs it), so this
tracker rebuilds, from public information only, every State field `vgcjax.env.obs.observe` reads, and leaves the rest
at vgcjax.battle.state.empty_state defaults. `observe` then runs unchanged on the result, so the policy sees the same
encoding as in training. Sources:

  own side    the |request| JSON at each decision (exact HP / max HP / status / stats / current item and ability /
              species forme / PS order / active PP / Mega availability) and the team this client uploaded (natures,
              SPs, the six sets in sheet order); PP of benched mons is the last request's, minus the moves the
              protocol showed since
  opponent    team preview |poke| lines (species, gender), |showteam| when sheets are open, and the protocol:
              brought mons in order of appearance (the engine's brought index is hidden information; observe only
              shows opponent refs by sheet index and sorts revealed mons by sheet index, so any bijection gives the
              same observation), public HP % + colour, status, boosts, forme, last move, faints
  both        field (weather / terrain / pseudo-weathers and their remaining turns, side conditions), Mega used,
              active turns, PublicEvents (arena/policy/protocol.py, the port of oracle/lib/protocol.js) and the Bo1
              reveals folded from them by the engine's own vgcjax/battle/revealed.py update

Hidden opponent fields observe masks under closed sheets (sheet item / ability / nature / moves, held item, ability,
can_mega, stats, SPs, PP) stay at placeholders: zeros, and HP is stored as a synthetic (hp, maxhp = 1000) pair whose
public percentage and colour are the ones the protocol showed.

Durations: a weather / terrain / pseudo-weather / side condition starts at its dex duration (cond_duration;
extended to 8 when the setter's item is a known extender: Heat / Damp / Smooth / Icy Rock, Terrain Extender, Light
Clay) and loses one turn at each '|upkeep' (the end-of-turn residual). An opponent's unrevealed extender is hidden
information the engine's observation shows (a documented difference).
"""
from __future__ import annotations

import json
import re

import numpy as np

from arena.policy import masks as MK
from arena.policy import protocol as P

BOOST7 = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
STAT5 = ["atk", "def", "spa", "spd", "spe"]
GENDER = {"M": 0, "F": 1}
EXTENDERS = {"sunnyday": "heatrock", "raindance": "damprock", "sandstorm": "smoothrock", "snowscape": "icyrock",
             "hail": "icyrock", "electricterrain": "terrainextender", "grassyterrain": "terrainextender",
             "mistyterrain": "terrainextender", "psychicterrain": "terrainextender", "reflect": "lightclay",
             "lightscreen": "lightclay", "auroraveil": "lightclay"}
WEATHER_ALIAS = {"snow": "snowscape", "sunnyday": "sunnyday", "raindance": "raindance", "sandstorm": "sandstorm"}


def _ids():
    from vgcjax.data import ids
    return ids


class _Idx:
    def __init__(self):
        ids = _ids()
        self.ids = ids
        self.species = {x: i for i, x in enumerate(ids.SPECIES)}
        self.moves = {x: i for i, x in enumerate(ids.MOVES)}
        self.items = {x: i for i, x in enumerate(ids.ITEMS)}
        self.abilities = {x: i for i, x in enumerate(ids.ABILITIES)}
        self.natures = {x: i for i, x in enumerate(ids.NATURES)}
        self.conds = {x: i for i, x in enumerate(ids.CONDITIONS)}
        from vgcjax.core.dex import load_tables_np
        t = load_tables_np()
        self.cond_duration = t["cond_duration"]
        self.species_mega = t["species_mega"]
        self.move_pp = t["move_pp"]


_IDX = None


def idx() -> _Idx:
    global _IDX
    if _IDX is None:
        _IDX = _Idx()
    return _IDX


def species_of_details(details: str) -> str:
    return P.to_id(str(details).split(",")[0].replace("-*", ""))


def forme_of(shown: str, sheet: str) -> str:
    """The species a protocol name stands for: the sheet's forme when PS shows only its base name (a cosmetic or
    ability forme: 'Greninja' for Greninja-Bond), else what was shown."""
    return sheet if sheet and sheet != shown and sheet.startswith(shown) else shown


def gender_of_details(details: str) -> int:
    for tok in str(details).split(",")[1:]:
        tok = tok.strip()
        if tok in GENDER:
            return GENDER[tok]
    return 2


def unpack_team(packed: str) -> list[dict]:
    """PS packed team -> [{species, item, ability, moves, nature, evs[6], gender, name}] (ids toID'd)."""
    out = []
    for s in packed.split("]"):
        if not s:
            continue
        f = s.split("|")
        f += [""] * (12 - len(f))
        evs = [int(x) if x else 0 for x in (f[6].split(",") if f[6] else [""] * 6)]
        evs += [0] * (6 - len(evs))
        out.append(dict(name=f[0], species=P.to_id(f[1] or f[0]), item=P.to_id(f[2]), ability=P.to_id(f[3]),
                        moves=[P.to_id(m) for m in f[4].split(",") if m], nature=P.to_id(f[5]) or "serious",
                        evs=evs, gender=f[7]))
    return out


def _match_species(sheet_species: list[str], sp: str) -> int:
    """Sheet index whose species is `sp` (exact, else the longest prefix match either way: hidden formes, Megas)."""
    for i, s in enumerate(sheet_species):
        if s == sp:
            return i
    best, n = -1, 0
    for i, s in enumerate(sheet_species):
        if s and (sp.startswith(s) or s.startswith(sp)):
            k = min(len(s), len(sp))
            if k > n:
                best, n = i, k
    return best


class Mon:
    __slots__ = ("sheet", "species", "hp", "maxhp", "status", "fainted", "item", "ability", "last_move",
                 "active_turns", "boosts", "can_mega", "is_active", "stats", "sp", "pp", "switched_in", "name")

    def __init__(self, sheet: int, name: str):
        self.sheet, self.name = sheet, name
        self.species = 0
        self.hp, self.maxhp = 0, 0
        self.status = 0
        self.fainted = False
        self.item = self.ability = 0
        self.last_move = 0
        self.active_turns = 0
        self.boosts = [0] * 7
        self.can_mega = False
        self.is_active = False
        self.stats = [0] * 5
        self.sp = [0] * 6
        self.pp = [0] * 4
        self.switched_in = 0


class Tracker:
    """One battle from one side's view. Feed every room line (`feed`), then `state()` / `observation()` at each of
    the side's decisions (after the request was fed)."""

    def __init__(self, side: str, team_packed: str | None = None, closed_sheets: bool = True):
        self.side = side
        self.p = 0 if side == "p1" else 1
        self.o = 1 - self.p
        self.closed = closed_sheets
        self.team_packed = team_packed
        self.own_sets = unpack_team(team_packed) if team_packed else None
        I = idx()
        self.sheet_species = [[""] * 6, [""] * 6]
        self.team = dict(species=np.zeros((2, 6), np.int16), item=np.zeros((2, 6), np.int16),
                         ability=np.zeros((2, 6), np.int16), nature=np.zeros((2, 6), np.int8),
                         gender=np.full((2, 6), 2, np.int8), moves=np.zeros((2, 6, 4), np.int16),
                         sp=np.zeros((2, 6, 6), np.int8))
        self.npoke = [0, 0]
        self.mons: list[list[Mon]] = [[], []]           # brought order b (opponent: order of appearance)
        self.names = [{}, {}]                           # protocol name -> b
        self.active = [[-1, -1], [-1, -1]]
        self.ps_order = [[0, 1, 2, 3], [0, 1, 2, 3]]
        self.pokemon_left = [6, 6]
        self.total_fainted = [0, 0]
        self.mega_used = [False, False]
        self.side_cond = [{}, {}]                       # cond index -> remaining turns
        self.weather, self.weather_dur = 0, 0
        self.terrain, self.terrain_dur = 0, 0
        self.pw = {}                                    # cond index -> remaining turns
        self.turn = 0
        self.started = False
        self.ended = False
        self.request = None
        self.records: list[list[int]] = []              # int PublicEvents, absolute order
        self.records_str: list[dict] = []
        self.unknown: list[str] = []
        self.last_mover = -1                            # ref of the last |move| line's user
        self.rev = None                                 # packed Revealed (i32[REV_N]) once folded
        self.rev_cursor = 0
        self.ots = False
        self._single_turn = set()
        self._I = I

    # ------------------------------------------------------------------ refs
    def _side_of(self, ident: str) -> int:
        return 0 if ident.startswith("p1") else 1

    def ref_of(self, ident) -> int:
        if not ident or ident in ("null", "undefined"):
            return -1
        m = re.match(r"^p([12])[a-z]?: (.*)$", ident)
        if not m:
            return -1
        s = int(m.group(1)) - 1
        b = self.names[s].get(m.group(2))
        return -1 if b is None else s * 4 + b

    def _mon(self, ident) -> Mon | None:
        r = self.ref_of(ident)
        return None if r < 0 else self.mons[r // 4][r % 4]

    def _slot(self, ident) -> int:
        m = re.match(r"^p[12]([ab])", ident or "")
        return -1 if not m else "ab".index(m.group(1))

    def _bring(self, s: int, name: str, details: str) -> int:
        """Brought index of `name` on side s, registering a newly seen opponent mon (sheet by species)."""
        if name in self.names[s]:
            return self.names[s][name]
        if s == self.p:
            return self._bring_own(name, details)
        sp = species_of_details(details)
        sheet = _match_species(self.sheet_species[s], sp)
        if sheet < 0:                                   # not on the previewed sheet (should not happen)
            sheet = len(self.mons[s]) % 6
        for b, mon in enumerate(self.mons[s]):          # own side: brought from the request already
            if mon.sheet == sheet:
                self.names[s][name] = b
                mon.name = name
                return b
        b = len(self.mons[s])
        if b >= 4:
            return 3
        mon = Mon(sheet, name)
        mon.species = self._I.species.get(sp, int(self.team["species"][s, sheet]))
        self.mons[s].append(mon)
        self.names[s][name] = b
        return b

    # ------------------------------------------------------------------ feeding
    def feed_many(self, lines) -> None:
        for line in lines:
            self.feed(line)

    def feed(self, line: str) -> None:
        if not line or line[0] != "|":
            return
        if line.startswith("|request|"):
            payload = line[9:]
            if payload:
                self.on_request(json.loads(payload))
            return
        parts = line.split("|")[1:]
        typ = parts[0]
        if typ == "poke":
            self._on_poke(parts)
            return
        if typ == "showteam":
            self._on_showteam(parts)
            return
        if typ == "teamsize":
            s = 0 if parts[1] == "p1" else 1
            self.pokemon_left[s] = int(parts[2])
            return
        if typ in ("win", "tie"):
            self.ended = True
            return
        # records first (refs resolved before this line's own state change, except a switch-in, which registers)
        if typ in ("switch", "drag", "replace"):
            s = self._side_of(parts[1])
            name = parts[1].split(": ", 1)[1]
            self._bring(s, name, parts[2])
        out: list[dict] = []
        try:
            P.reduce_line(line, self.ref_of, out)
        except (ValueError, IndexError) as e:
            self.unknown.append(f"{line} ({e})")
            out = []
        for r in out:
            if r["kind"] == "UNKNOWN":
                self.unknown.append(line)
                continue
            enc = P.encode(r, self.turn if r["kind"] != "TURN" else int(r["v1"]))
            if enc is not None:
                self.records.append(enc)
                self.records_str.append(r)
        try:
            self._apply(typ, parts, line)
        except (ValueError, IndexError, KeyError) as e:
            self.unknown.append(f"{line} (state: {e!r})")

    # ------------------------------------------------------------------ team preview / sheets
    def _on_poke(self, parts):
        s = 0 if parts[1] == "p1" else 1
        i = self.npoke[s]
        if i >= 6:
            return
        self.npoke[s] += 1
        sp = species_of_details(parts[2])
        self.sheet_species[s][i] = sp
        self.team["species"][s, i] = self._I.species.get(sp, 0)
        self.team["gender"][s, i] = gender_of_details(parts[2])
        if s == self.p and self.own_sets:
            j = _match_species([x["species"] for x in self.own_sets], sp)
            if j >= 0:
                self._own_sheet_row(i, self.own_sets[j])
                self.sheet_species[s][i] = self.own_sets[j]["species"]
                self.team["species"][s, i] = self._I.species.get(self.own_sets[j]["species"], self.team["species"][s, i])

    def _own_sheet_row(self, i, st):
        I = self._I
        self.team["item"][self.p, i] = I.items.get(st["item"], 0)
        self.team["ability"][self.p, i] = I.abilities.get(st["ability"], 0)
        self.team["nature"][self.p, i] = I.natures.get(st["nature"], 0)
        for j in range(4):
            self.team["moves"][self.p, i, j] = I.moves.get(st["moves"][j], 0) if j < len(st["moves"]) else 0
        self.team["sp"][self.p, i] = st["evs"][:6]

    def _on_showteam(self, parts):
        """|showteam|pN|<packed>: open team sheets (no SPs). The opponent's rows become its full sets."""
        s = 0 if parts[1] == "p1" else 1
        sets = unpack_team("|".join(parts[2:]))
        I = self._I
        if s == self.o:
            self.ots = True
        for st in sets:
            i = _match_species(self.sheet_species[s], st["species"])
            if i < 0:
                continue
            if s == self.o:
                self.team["item"][s, i] = I.items.get(st["item"], 0)
                self.team["ability"][s, i] = I.abilities.get(st["ability"], 0)
                self.team["nature"][s, i] = I.natures.get(st["nature"], 0)
                for j in range(4):
                    self.team["moves"][s, i, j] = I.moves.get(st["moves"][j], 0) if j < len(st["moves"]) else 0

    # ------------------------------------------------------------------ request (own side, authoritative)
    def on_request(self, req: dict) -> None:
        self.request = req
        if req.get("wait"):
            return
        mons = req["side"]["pokemon"]
        I = self._I
        if req.get("teamPreview"):
            for i, pm in enumerate(mons[:6]):           # sheet order = the uploaded team's order
                sp = species_of_details(pm["details"])
                if not self.sheet_species[self.p][i]:
                    self.sheet_species[self.p][i] = sp
                    self.team["species"][self.p, i] = I.species.get(sp, 0)
                    self.team["gender"][self.p, i] = gender_of_details(pm["details"])
                if self.own_sets:
                    j = _match_species([x["species"] for x in self.own_sets], sp)
                    if j >= 0:
                        self._own_sheet_row(i, self.own_sets[j])
                        self.sheet_species[self.p][i] = self.own_sets[j]["species"]
                        self.team["species"][self.p, i] = I.species.get(self.own_sets[j]["species"],
                                                                        self.team["species"][self.p, i])
                else:                                   # no uploaded team: the request's own view (no nature / SP)
                    self.team["item"][self.p, i] = I.items.get(pm.get("item") or "", 0)
                    self.team["ability"][self.p, i] = I.abilities.get(pm.get("baseAbility") or "", 0)
                    for j, mv in enumerate(pm.get("moves", [])[:4]):
                        self.team["moves"][self.p, i, j] = I.moves.get(mv, 0)
            return
        s = self.p
        if not self.mons[s]:                            # first post-preview request: brought order = PS order
            for pm in mons[:4]:
                name = pm["ident"].split(": ", 1)[1]
                self._bring_own(name, pm["details"])
        order = []
        for j, pm in enumerate(mons[:4]):
            name = pm["ident"].split(": ", 1)[1]
            b = self._bring_own(name, pm["details"])
            order.append(b)
            mon = self.mons[s][b]
            hp_, mx, stt, fnt = P.condition(pm["condition"])
            mon.hp, mon.fainted = hp_, fnt
            if mx:
                mon.maxhp = mx
            if not fnt:                                 # a fainted mon's status: PS checkFainted / switch-out (_apply)
                mon.status = I.conds.get(stt, 0) if stt else 0
            mon.stats = [int(pm["stats"][k]) for k in STAT5]
            mon.item = I.items.get(pm.get("item") or "", 0)
            mon.ability = I.abilities.get(pm.get("ability") or "", 0)
            mon.species = I.species.get(forme_of(species_of_details(pm["details"]), self.sheet_species[s][mon.sheet]),
                                        mon.species)
            mon.is_active = bool(pm.get("active")) and not fnt
        self.ps_order[s] = order + [b for b in range(4) if b not in order]
        for k, act in enumerate((req.get("active") or [])[:2]):
            b = self.ps_order[s][k]
            mon = self.mons[s][b]
            moves = act.get("moves") or []
            if len(moves) > 1 or (moves and "pp" in moves[0] and not MK.is_locked(act)):
                for j, mv in enumerate(moves[:4]):
                    if "pp" in mv:
                        sheet_moves = list(self.team["moves"][s, mon.sheet])
                        jj = sheet_moves.index(I.moves.get(mv["id"], -1)) if I.moves.get(mv["id"], -1) in sheet_moves else j
                        mon.pp[jj] = int(mv["pp"])
        # Mega availability (PS pokemon.canMegaEvo; the request offers it per active slot while the side has not
        # Mega Evolved). Per mon: its species + held item form a Mega pair (vgcjax/battle/init.py build_mon).
        for mon in self.mons[s]:
            mon.can_mega = (not self.mega_used[s]) and self._mega_pair(mon.species, mon.item)

    def _mega_pair(self, species: int, item: int) -> bool:
        mega = self._I.species_mega[species]
        return bool(item > 0 and np.any((mega[:, 0] == item) & (mega[:, 1] > 0)))

    def _bring_own(self, name, details) -> int:
        s = self.p
        if name in self.names[s]:
            return self.names[s][name]
        sp = species_of_details(details)
        sheet = _match_species(self.sheet_species[s], sp)
        b = len(self.mons[s])
        mon = Mon(sheet, name)
        mon.species = self._I.species.get(sp, 0)
        if self.own_sets and sheet >= 0:
            mon.sp = list(int(x) for x in self.team["sp"][s, sheet])
            mv = self.team["moves"][s, sheet]
            mon.pp = [int(self._I.move_pp[m]) if m > 0 else 0 for m in mv]
        self.mons[s].append(mon)
        self.names[s][name] = b
        return b

    # ------------------------------------------------------------------ protocol -> state
    def _hp_from(self, s, mon: Mon, text):
        if s == self.p:
            hp_, mx, stt, fnt = P.condition(text)
            mon.hp = hp_
            if mx and mx != 100 or (mx == 100 and mon.maxhp in (0, 100)):
                mon.maxhp = mx or mon.maxhp
        else:
            pct, colour = P.hp(text)
            mon.maxhp = 1000
            mon.hp = 0 if pct == 0 else 10 * pct + (5 if colour == 0 else 1 if colour == 1 else 0)
            if pct == 1 and colour == 0:
                mon.hp = 5

    def _status_from(self, mon: Mon, text):
        toks = str(text).split(" ")
        if len(toks) > 1 and toks[1] != "fnt":
            mon.status = self._I.conds.get(toks[1], 0)
        elif len(toks) == 1 and toks[0] != "0":
            mon.status = 0

    def _clear_volatile(self, mon: Mon):
        mon.boosts = [0] * 7
        mon.last_move = 0

    def _apply(self, typ, parts, line):
        I = self._I
        tags = [x for x in parts if x.startswith("[")]
        if typ in ("switch", "drag"):
            s = self._side_of(parts[1])
            k = self._slot(parts[1])
            b = self.names[s][parts[1].split(": ", 1)[1]]
            old = self.active[s][k]
            if old >= 0 and old != b:
                om = self.mons[s][old]
                om.is_active = False
                self._clear_volatile(om)
                if om.fainted:
                    om.status = 0
            self.active[s][k] = b
            mon = self.mons[s][b]
            mon.is_active = True
            mon.active_turns = 0
            mon.switched_in += 1
            mon.fainted = False
            self._clear_volatile(mon)
            mon.species = I.species.get(forme_of(species_of_details(parts[2]), self.sheet_species[s][mon.sheet]),
                                        mon.species)
            self._hp_from(s, mon, parts[3])
            self._status_from(mon, parts[3])
            if s == self.p:                              # PS swaps the two side.pokemon positions
                po = self.ps_order[s]
                if b in po and old in po and old >= 0:
                    i, j = po.index(b), po.index(old)
                    po[i], po[j] = po[j], po[i]
            if not self.started:
                self.started = True
        elif typ == "swap":
            s = self._side_of(parts[1])
            k = self._slot(parts[1])
            n = int(parts[2])
            if 0 <= n < 2 and n != k:
                a = self.active[s]
                a[k], a[n] = a[n], a[k]
                if s == self.p:
                    po = self.ps_order[s]
                    po[k], po[n] = po[n], po[k]
        elif typ in ("-damage", "-heal", "-sethp"):
            mon = self._mon(parts[1])
            if mon is not None:
                self._hp_from(self._side_of(parts[1]), mon, parts[2])
                self._status_from(mon, parts[2])
        elif typ == "faint":
            s = self._side_of(parts[1])
            mon = self._mon(parts[1])
            if mon is not None:
                mon.fainted, mon.hp, mon.is_active = True, 0, False
                self._clear_volatile(mon)
                self.pokemon_left[s] -= 1
                self.total_fainted[s] += 1

        elif typ == "-status":
            mon = self._mon(parts[1])
            if mon is not None:
                mon.status = I.conds.get(parts[2], 0)
        elif typ == "-curestatus":
            mon = self._mon(parts[1])
            if mon is not None:
                mon.status = 0
        elif typ == "-cureteam":
            s = self._side_of(parts[1])
            for mon in self.mons[s]:
                mon.status = 0
        elif typ in ("-boost", "-unboost"):
            mon = self._mon(parts[1])
            if mon is not None and parts[2] in BOOST7:
                k = BOOST7.index(parts[2])
                d = int(parts[3]) * (-1 if typ == "-unboost" else 1)
                mon.boosts[k] = max(-6, min(6, mon.boosts[k] + d))
        elif typ == "-setboost":
            mon = self._mon(parts[1])
            if mon is not None and parts[2] in BOOST7:
                mon.boosts[BOOST7.index(parts[2])] = int(parts[3])
        elif typ == "-clearboost":
            mon = self._mon(parts[1])
            if mon is not None:
                mon.boosts = [0] * 7
        elif typ == "-clearallboost":
            for s in range(2):
                for b in self.active[s]:
                    if b >= 0:
                        self.mons[s][b].boosts = [0] * 7
        elif typ == "-clearnegativeboost":
            mon = self._mon(parts[1])
            if mon is not None:
                mon.boosts = [max(0, x) for x in mon.boosts]
        elif typ == "-clearpositiveboost":
            mon = self._mon(parts[1])
            if mon is not None:
                mon.boosts = [min(0, x) for x in mon.boosts]
        elif typ == "-invertboost":
            mon = self._mon(parts[1])
            if mon is not None:
                mon.boosts = [-x for x in mon.boosts]
        elif typ == "-copyboost":
            a, b_ = self._mon(parts[1]), self._mon(parts[2])
            if a is not None and b_ is not None:
                a.boosts = list(b_.boosts)
        elif typ == "-swapboost":
            a, b_ = self._mon(parts[1]), self._mon(parts[2])
            if a is not None and b_ is not None:
                stats = [x.strip() for x in parts[3].split(",")] if len(parts) > 3 and parts[3] and not parts[3].startswith("[") else BOOST7
                for st in stats:
                    if st in BOOST7:
                        k = BOOST7.index(st)
                        a.boosts[k], b_.boosts[k] = b_.boosts[k], a.boosts[k]
        elif typ == "-transform":
            a, b_ = self._mon(parts[1]), self._mon(parts[2])
            if a is not None and b_ is not None:
                a.boosts = list(b_.boosts)
                a.species = b_.species
        elif typ == "detailschange":
            mon = self._mon(parts[1])
            if mon is not None:
                mon.species = I.species.get(species_of_details(parts[2]), mon.species)
        elif typ == "-formechange":
            mon = self._mon(parts[1])
            if mon is not None:
                mon.species = I.species.get(P.to_id(parts[2]), mon.species)
        elif typ == "-mega":
            s = self._side_of(parts[1])
            self.mega_used[s] = True
            for mon in self.mons[s]:
                mon.can_mega = False
        elif typ == "move":
            r = self.ref_of(parts[1])
            self.last_mover = r
            frm = next((x for x in tags if x.startswith("[from]")), "")
            if r >= 0 and (not frm or "lockedmove" in frm):
                mon = self.mons[r // 4][r % 4]
                mid = I.moves.get(P.to_id(parts[2]), 0)
                mon.last_move = mid
                if r // 4 == self.p and not frm and mid in list(self.team["moves"][self.p, mon.sheet]):
                    j = list(self.team["moves"][self.p, mon.sheet]).index(mid)
                    mon.pp[j] = max(0, mon.pp[j] - 1)
        elif typ == "cant":
            pass
        elif typ == "-weather":
            w = P.to_id(parts[1])
            if w == "none":
                self.weather, self.weather_dur = 0, 0
            elif "[upkeep]" not in tags:
                c = I.conds.get(WEATHER_ALIAS.get(w, w), 0)
                self.weather = c
                src = self._source(tags)
                self.weather_dur = self._duration(c, w, src)
        elif typ == "-fieldstart":
            k, name = P.from_effect(parts[1])
            c = I.conds.get(name, 0)
            if c:
                kind = self._cond_kind(c)
                src = self._source(tags)
                if kind == "TERRAIN":
                    self.terrain, self.terrain_dur = c, self._duration(c, name, src)
                elif kind == "PW":
                    self.pw[c] = self._duration(c, name, src)
        elif typ == "-fieldend":
            k, name = P.from_effect(parts[1])
            c = I.conds.get(name, 0)
            if c == self.terrain:
                self.terrain, self.terrain_dur = 0, 0
            self.pw.pop(c, None)
        elif typ == "-sidestart":
            s = 0 if parts[1].startswith("p1") else 1
            k, name = P.from_effect(parts[2])
            c = I.conds.get(name, 0)
            if c and self._cond_kind(c) == "SIDE":
                src = self.last_mover
                self.side_cond[s][c] = self._duration(c, name, src)
        elif typ == "-singleturn":
            # Wide Guard / Quick Guard (/ Crafty Shield, Mat Block) are one-turn side conditions shown by '-singleturn'
            k, name = P.from_effect(parts[2])
            c = I.conds.get(name, 0)
            if c and self._cond_kind(c) == "SIDE":
                s = self._side_of(parts[1])
                self.side_cond[s][c] = max(int(self._I.cond_duration[c]), 1)
                self._single_turn.add(c)
        elif typ == "-sideend":
            s = 0 if parts[1].startswith("p1") else 1
            k, name = P.from_effect(parts[2])
            self.side_cond[s].pop(I.conds.get(name, 0), None)
        elif typ == "upkeep":
            # PS checkFainted (sim/battle.ts:2557-2566, run once the turn's queue is empty: after the residual): a
            # fainted active of a side that can switch gets status 'fnt' (cleared when it is switched out)
            for s in range(2):
                alive_active = sum(1 for b in self.active[s] if b >= 0 and not self.mons[s][b].fainted)
                if self.pokemon_left[s] - alive_active > 0:
                    for b in self.active[s]:
                        if b >= 0 and self.mons[s][b].fainted:
                            self.mons[s][b].status = I.conds.get("fnt", 0)
            if self.weather_dur > 0:
                self.weather_dur -= 1
            if self.terrain_dur > 0:
                self.terrain_dur -= 1
            for c in list(self.pw):
                if self.pw[c] > 0:
                    self.pw[c] -= 1
            for s in range(2):
                for c in list(self.side_cond[s]):
                    if self.side_cond[s][c] > 0:
                        self.side_cond[s][c] -= 1
                        if self.side_cond[s][c] == 0 and c in self._single_turn:   # ends silently
                            self.side_cond[s].pop(c)
        elif typ == "turn":
            self.turn = int(parts[1])
            for s in range(2):
                for b in self.active[s]:
                    if b >= 0 and not self.mons[s][b].fainted:
                        self.mons[s][b].active_turns += 1
            self.last_mover = -1

    def _cond_kind(self, c: int) -> str:
        ids = self._I.ids
        for kind in ids.COND_KINDS:
            lo, hi = getattr(ids, f"{kind}_BASE", None), getattr(ids, f"{kind}_END", None)
            if lo is not None and lo <= c < hi:
                return kind
        if c in (ids.COND_ELECTRICTERRAIN, ids.COND_GRASSYTERRAIN, ids.COND_MISTYTERRAIN, ids.COND_PSYCHICTERRAIN):
            return "TERRAIN"
        return ""

    def _source(self, tags) -> int:
        of = next((x for x in tags if x.startswith("[of]")), "")[5:]
        return self.ref_of(of) if of else self.last_mover

    def _known_item(self, ref: int) -> int:
        """The item a ref is known to hold: own side exactly (request), the opponent's only once revealed."""
        if ref < 0:
            return 0
        s, b = ref // 4, ref % 4
        if b >= len(self.mons[s]):
            return 0
        mon = self.mons[s][b]
        if s == self.p:
            return mon.item
        if not self.closed:
            return int(self.team["item"][s, mon.sheet])
        rv = self.revealed()
        return int(rv["item"][s, mon.sheet]) if rv is not None else 0

    def _duration(self, c: int, name: str, src: int) -> int:
        d = int(self._I.cond_duration[c]) if c < len(self._I.cond_duration) else 0
        ext = EXTENDERS.get(name)
        if ext and d and self._known_item(src) == self._I.items.get(ext, -1):
            d = 8
        return d

    # ------------------------------------------------------------------ Bo1 reveals (engine reducer)
    def fold_reveals(self):
        """Fold the records not yet folded with vgcjax/battle/revealed.py update (jitted; NE records per call)."""
        from vgcjax.battle import state as S
        st = {}
        n = len(self.records)
        while self.rev_cursor < n:
            hi = min(n, self.rev_cursor + S.NE)
            st = self._fill_events(st, hi)
            st["events_rev"] = self.rev
            self.rev = _rev_update(self._as_state(st), self.rev_cursor, hi)
            self.rev_cursor = hi
        return self.rev

    def revealed(self):
        if self.rev is None:
            return None
        from vgcjax.battle import state as S
        rv = S.unpack_revealed(np.asarray(self.rev))
        return dict(item=np.asarray(rv.item), ability=np.asarray(rv.ability), moves=np.asarray(rv.moves),
                    taint=np.asarray(rv.taint))

    # ------------------------------------------------------------------ State
    def phase(self) -> int:
        from vgcjax.battle import state as S
        ph = MK.phase_of(self.request or {})
        return {"preview": S.PREVIEW, "switch": S.SWITCH, "move": S.MOVE}.get(ph, S.MOVE)

    def _fill_events(self, st: dict, hi: int) -> dict:
        from vgcjax.battle import state as S
        buf = np.zeros((S.NE, 8), np.int16)
        for a in range(max(0, hi - S.NE), hi):
            buf[a % S.NE] = np.asarray(self.records[a], np.int64).astype(np.int16)
        st["events_buf"], st["events_count"] = buf, hi
        return st

    def _as_state(self, extra: dict):
        """A numpy engine State with every field observe / revealed.py read set from the tracker."""
        from vgcjax.battle import state as S
        import jax
        team = S.Team(**{k: v.copy() for k, v in self.team.items()})
        st = jax.tree_util.tree_map(np.array, S.empty_state(team))
        m, sd, meta, f = st.mons, st.sides, st.meta, st.field
        meta.phase[...] = self.phase()
        meta.turn[...] = self.turn
        meta.mid_turn[...] = self.phase() == S.SWITCH
        for s in range(2):
            for b, mon in enumerate(self.mons[s][:4]):
                sd.brought_sheet_idx[s, b] = mon.sheet
                m.sheet_idx[s, b] = mon.sheet
                m.species[s, b] = mon.species
                m.base_species[s, b] = self.team["species"][s, mon.sheet]
                m.hp[s, b], m.maxhp[s, b] = mon.hp, mon.maxhp
                m.status[s, b] = mon.status
                m.fainted[s, b] = mon.fainted
                m.item[s, b], m.ability[s, b] = mon.item, mon.ability
                m.last_move[s, b] = mon.last_move
                m.active_turns[s, b] = mon.active_turns
                m.boosts[s, b] = mon.boosts
                m.can_mega[s, b] = mon.can_mega
                m.is_active[s, b] = mon.is_active
                m.stats[s, b] = mon.stats
                m.sp[s, b] = mon.sp
                m.pp[s, b] = mon.pp
                m.move_ids[s, b] = self.team["moves"][s, mon.sheet]
                m.previously_switched_in[s, b] = min(mon.switched_in, 127)
            sd.active[s] = self.active[s]
            sd.ps_order[s] = self.ps_order[s]
            sd.pokemon_left[s] = self.pokemon_left[s]
            sd.total_fainted[s] = self.total_fainted[s]
            sd.mega_used[s] = self.mega_used[s]
            bits = 0
            ids = self._I.ids
            for c, d in self.side_cond[s].items():
                k = c - ids.SIDE_BASE
                bits |= 1 << k
                sd.side_cond_state[s, k, 0] = d
            sd.side_cond_bits[s] = bits
        f.weather[...] = self.weather
        f.weather_state[0] = self.weather_dur
        f.terrain[...] = self.terrain
        f.terrain_state[0] = self.terrain_dur
        bits = 0
        for c, d in self.pw.items():
            k = c - self._I.ids.PW_BASE
            bits |= 1 << k
            f.pw_state[k, 0] = d
        f.pw_bits[...] = bits
        ev = st.events
        if "events_buf" in extra:
            ev.buf[...] = extra["events_buf"]
            ev.count[...] = extra["events_count"]
            ev.fin[...] = extra["events_count"]
        if extra.get("events_rev") is not None:
            ev.rev[...] = np.asarray(extra["events_rev"])
        return st

    def state(self):
        """The numpy engine State at the current point (reveals folded)."""
        if self.closed:
            self.fold_reveals()
        st = self._fill_events({}, len(self.records))
        st["events_rev"] = self.rev
        return self._as_state(st)

    # ------------------------------------------------------------------ masks / choices
    def brought_of_pos(self) -> list[int]:
        return list(self.ps_order[self.p])

    def masks(self):
        """Request masks for both sides' arrays (the other side pass-only), as api.legal_masks returns them."""
        req = self.request or {}
        ill = bool(np.any(self.team["ability"][self.p] == self._I.ids.ABILITY_ILLUSION))
        mk = MK.request_masks(req, self.brought_of_pos(), ill)
        slot = np.zeros((2, 2, MK.NA), bool)
        slot[:, :, 28] = True
        pair = np.ones((2, MK.NA, MK.NA), bool)
        prev = np.zeros((2, 360), bool)
        slot[self.p], pair[self.p], prev[self.p] = mk["slot"], mk["pair_ok"], mk["preview"]
        return dict(slot=slot, pair_ok=pair, preview=prev), mk


_REV_JIT = {}


def _rev_update(st, lo: int, hi: int):
    """revealed.py update over records [lo, hi) of `st` (whose ring holds them), returning the packed Revealed."""
    import jax
    import jax.numpy as jnp
    from vgcjax.battle import revealed as RV
    from vgcjax.battle import state as S
    from vgcjax.core.dex import load_dex
    if "f" not in _REV_JIT:
        dex = load_dex("impl")

        def f(st, cursor):
            rv = RV.revealed(st).replace(cursor=cursor)
            st = st.replace(events=st.events.replace(rev=S.pack_revealed(rv)))
            return RV.update(st, dex).events.rev
        _REV_JIT["f"] = jax.jit(f)
    return np.asarray(_REV_JIT["f"](jax.tree_util.tree_map(jnp.asarray, st), jnp.asarray(lo, jnp.int32)))
