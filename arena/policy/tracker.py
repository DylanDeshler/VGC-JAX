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

Durations, species and Illusion follow docs/design/08-rl-interface.md §4.4 (the contract of env/obs.py observe):
every timed effect keeps `elapsed` = the '|upkeep' lines since the line that started it and its source (the [of] mon,
else the last mover); its counter is the true remainder D - elapsed when the observer knows the source's item (own
mon; opponent with open sheets or a revealed item; D = 8 with the matching extender, else base = cond_duration), else
base - elapsed while elapsed < base, then 8 - elapsed (an extender showed itself by keeping it up); side conditions
max(counter, 1) while present, pseudo-weathers base - elapsed. Opponent rows show the species of the latest
details line (Greninja-Bond reads 'Greninja'); a disguised Zoroark is the disguise's row until '|replace|'.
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
EXTENDED = 8                # every extender's durationCallback (Light Clay, the weather rocks, Terrain Extender)
EXTENDER = {"sunnyday": "heatrock", "raindance": "damprock", "sandstorm": "smoothrock", "snowscape": "icyrock",
            "reflect": "lightclay", "lightscreen": "lightclay", "auroraveil": "lightclay",
            "electricterrain": "terrainextender", "grassyterrain": "terrainextender",
            "psychicterrain": "terrainextender", "mistyterrain": "terrainextender"}
# public volatiles observe shows (== vgcjax/env/obs.py VOL_PUBLIC; tests/unit/test_arena_policy.py checks)
VOL_PUBLIC = ("substitute", "taunt", "encore", "disable", "confusion", "leechseed", "yawn", "saltcure", "torment",
              "healblock", "perishsong", "partiallytrapped", "focusenergy", "attract", "curse", "syrupbomb",
              "magnetrise", "smackdown", "aquaring", "ingrain", "charge", "flashfire", "stockpile", "mustrecharge",
              "noretreat", "octolock", "dragoncheer", "glaiverush", "throatchop", "imprison")
VOL_SET = frozenset(VOL_PUBLIC)
TOX_STAGE_SLOT = 1          # status_state slot of tox 'stage' (effects/statuses.py CO.fields; slot 0 = duration)
# moves that run the StallMove check (PS data/moves.ts: addVolatile('stall') on success) and the -singleturn effect
# names their success shows
STALL_MOVES = frozenset(("protect", "detect", "endure", "kingsshield", "spikyshield", "banefulbunker", "silktrap",
                         "burningbulwark", "obstruct", "maxguard", "quickguard", "wideguard"))
STALL_SHOWN = frozenset(("protect", "endure", "maxguard", "quickguard", "wideguard"))
TRAP_MOVES = frozenset(("bind", "wrap", "firespin", "whirlpool", "sandtomb", "clamp", "infestation", "magmastorm",
                        "snaptrap", "thundercage"))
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
        self.species_types = t["species_types"]
        self.species_weight_hg = t["species_weight_hg"]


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
                 "active_turns", "boosts", "can_mega", "is_active", "stats", "sp", "pp", "switched_in", "name",
                 "base_ability", "last_item", "types", "added_type", "transformed", "species_before",
                 "pp_before", "vol", "tox_stage", "stall_left")
    BATTLE = ("hp", "maxhp", "status", "fainted", "last_move", "active_turns", "boosts", "is_active", "switched_in",
              "added_type", "transformed", "vol", "tox_stage", "stall_left")       # what a disguised Zoroark carries over to its own row at '|replace|'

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
        self.base_ability = 0
        self.last_item = 0
        self.types = None
        self.added_type = 0
        self.transformed = False
        self.species_before = 0
        self.pp_before = [0] * 4
        self.vol = {}                 # public volatiles (vgcjax/env/obs.py VOL_PUBLIC id -> value; perishsong: count)
        self.tox_stage = 0            # toxic residual stage (one per shown residual, 0 at each switch-in)
        self.stall_left = 0           # the 'stall' volatile's duration (2 on a successful Protect-like)

    def copy(self) -> "Mon":
        m = Mon(self.sheet, self.name)
        for k in self.__slots__:
            v = getattr(self, k)
            setattr(m, k, list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v)
        return m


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
        self.side_cond = [{}, {}]                       # cond index -> elapsed upkeeps (08 §4.4)
        self.weather, self.weather_el = 0, 0
        self.terrain, self.terrain_el = 0, 0
        self.pw = {}                                    # cond index -> elapsed upkeeps
        self.src = {}                                   # "w" / "t" / (side, cond) -> (source ref, own item then)
        self.pressure = set()                           # opponent refs whose Pressure has been shown
        self.pre_switch = {}                            # (side, b) -> Mon before its latest switch-in (Illusion)
        self._own_ordered = False
        self.shadow = [{}, {}]                          # slot -> hidden real mon while an Illusion copies it
        self.keep_boards = False                        # Bo1 belief likelihoods: push_board at every request
        self.boards: list = []                          # (board State, record count) per decision point
        self._board_count = 0                           # record count at the last pushed board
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

    def state_ref(self, ident) -> int:
        """The ref whose battle state a line changes. Records keep the protocol's name (ref_of: under Illusion the
        disguise, as the engine's PublicEvents do); the own side's state goes to the mon really in the named slot
        (a disguised own Zoroark is named after its disguise)."""
        r = self.ref_of(ident)
        k = self._slot(ident)
        if k >= 0 and self._side_of(ident) == self.p:
            b = self.active[self.p][k]
            if b >= 0 and b != r % 4 and self._is_illusion_own(b):
                return self.p * 4 + b
        return r

    def _mon(self, ident) -> Mon | None:
        k = self._slot(ident)
        if k >= 0 and k in self.shadow[self._side_of(ident)]:
            return self.shadow[self._side_of(ident)][k]
        r = self.state_ref(ident)
        return None if r < 0 else self.mons[r // 4][r % 4]

    def _is_illusion_own(self, b) -> bool:
        mon = self.mons[self.p][b]
        ill = self._I.abilities.get("illusion", -1)
        return mon.ability == ill or (mon.sheet >= 0 and int(self.team["ability"][self.p, mon.sheet]) == ill)

    def _own_switch_target(self, k: int, name: str, cond: str) -> int:
        """Brought index of the own mon a switch line brings in. Under Illusion the line names the disguise but shows
        the Zoroark's own exact HP / max HP (PS Pokemon.getDetails / getHealth), which picks it out."""
        b = self.names[self.p][name]
        _, mx, _, _ = P.condition(cond)
        mon = self.mons[self.p][b]
        other = self.active[self.p][1 - k]
        clash = (mon.maxhp and mx and mon.maxhp != mx) or (b == other and not mon.fainted)
        if not clash:
            return b
        for bb, m in enumerate(self.mons[self.p]):
            if bb != b and self._is_illusion_own(bb) and not m.fainted and bb != other and (not mx or m.maxhp == mx):
                return bb
        return b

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
                # open sheets show the true species (Greninja-Bond stays Greninja-Bond: 08 §4.4)
                self.team["species"][s, i] = I.species.get(st["species"], int(self.team["species"][s, i]))
                self.team["item"][s, i] = I.items.get(st["item"], 0)
                self.team["ability"][s, i] = I.abilities.get(st["ability"], 0)
                self.team["nature"][s, i] = I.natures.get(st["nature"], 0)
                for j in range(4):
                    self.team["moves"][s, i, j] = I.moves.get(st["moves"][j], 0) if j < len(st["moves"]) else 0

    # ------------------------------------------------------------------ request (own side, authoritative)
    def on_request(self, req: dict) -> None:
        self._on_request(req)
        if self.keep_boards and self.closed:
            self.push_board()

    def _on_request(self, req: dict) -> None:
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
        if not self._own_ordered:                       # first post-preview request: brought order = PS order
            self._order_own(mons)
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
            mon.base_ability = I.abilities.get(pm.get("baseAbility") or "", 0)
            if not mon.transformed:                     # the request's details keep the untransformed species
                mon.species = I.species.get(forme_of(species_of_details(pm["details"]), self.sheet_species[s][mon.sheet]),
                                            mon.species)
            mon.is_active = bool(pm.get("active")) and not fnt
        self.ps_order[s] = order + [b for b in range(4) if b not in order]
        for k, act in enumerate((req.get("active") or [])[:2]):
            b = self.ps_order[s][k]
            mon = self.mons[s][b]
            moves = act.get("moves") or []
            if mon.transformed:                         # the copied moves (5 PP each), in their own order
                for j, mv in enumerate(moves[:4]):
                    if "pp" in mv:
                        mon.pp[j] = int(mv["pp"])
                continue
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

    def _order_own(self, mons):
        """Register the own brought mons in the request's (PS) order. Lead switch-ins seen before it were registered
        by name; under Illusion that name is the disguise's, so their battle state moves by slot (actives come first
        in the request, in slot order) and the records' own refs are remapped by name."""
        s = self.p
        old, old_active = self.mons[s], list(self.active[s])
        self.mons[s], self.names[s] = [], {}
        for pm in mons[:4]:
            self._bring_own(pm["ident"].split(": ", 1)[1], pm["details"])
        for k, ob in enumerate(old_active):
            if ob >= 0 and k < len(mons) and mons[k].get("active"):
                src, dst = old[ob], self.mons[s][k]
                if src.transformed:
                    dst.species_before, dst.species, dst.pp_before = dst.species, src.species, list(dst.pp)
                for key in Mon.BATTLE:
                    v = getattr(src, key)
                    setattr(dst, key, list(v) if isinstance(v, list) else v)
                self.active[s][k] = k
        remap = {ob: self.names[s].get(m.name, ob) for ob, m in enumerate(old)}
        from vgcjax.battle import events as EV
        for r in self.records:
            for col in (2, 3):
                v = r[col]
                if v >= 0 and v // 4 == s and not (col == 2 and r[1] in (EV.EV_SIDESTART, EV.EV_SIDEEND)):
                    r[col] = s * 4 + remap.get(v % 4, v % 4)
        for r in self.records_str:
            for key in ("actor", "target"):
                v = r.get(key)
                if isinstance(v, int) and v >= 0 and v // 4 == s and not (key == "actor" and r["kind"] in ("SIDESTART", "SIDEEND")):
                    r[key] = s * 4 + remap.get(v % 4, v % 4)
        self._own_ordered = True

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
        mon.vol = {}
        mon.stall_left = 0
        mon.tox_stage = 0
        if mon.transformed:                              # Transform ends with the switch-out / faint
            mon.transformed = False
            mon.species, mon.pp = mon.species_before, list(mon.pp_before)

    def _apply(self, typ, parts, line):
        I = self._I
        tags = [x for x in parts if x.startswith("[")]
        if typ in ("switch", "drag"):
            s = self._side_of(parts[1])
            k = self._slot(parts[1])
            name = parts[1].split(": ", 1)[1]
            b = self._own_switch_target(k, name, parts[3]) if s == self.p else self.names[s][name]
            self.pre_switch[(s, b)] = self.mons[s][b].copy()
            old = self.active[s][k]
            if k in self.shadow[s]:                      # the hidden real mon of this slot leaves (see below)
                self.shadow[s].pop(k)
                old = -1
            if s == self.o and b == self.active[s][1 - k] and not self.mons[s][b].fainted and (1 - k) not in self.shadow[s]:
                # an Illusion disguised as the active ally (PS: any non-fainted mon to its right). observe shows
                # the disguise's row with the switched-in mon's state and hides the real one (08 §4.4); the real
                # one's lines (its slot) go to a hidden shadow until it leaves or the Illusion ends
                self.shadow[s][1 - k] = self.mons[s][b].copy()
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
            mon.species = self._shown_species(s, mon, parts[2])
            self._hp_from(s, mon, parts[3])
            self._status_from(mon, parts[3])
            if s == self.p:                              # PS swaps the two side.pokemon positions
                po = self.ps_order[s]
                if b in po and old in po and old >= 0:
                    i, j = po.index(b), po.index(old)
                    po[i], po[j] = po[j], po[i]
            if not self.started:
                self.started = True
        elif typ == "replace":
            self._on_replace(parts)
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
                frm = next((x for x in tags if x.startswith("[from]")), "")
                # tox residual (PS conditions.ts tox onResidual: stage++ then damage; Poison Heal heals instead)
                if mon.status == I.conds.get("tox", -1) and (
                        (typ == "-damage" and frm == "[from] psn")
                        or (typ == "-heal" and P.to_id(frm[6:]) in ("abilitypoisonheal", "poisonheal"))):
                    mon.tox_stage = min(mon.tox_stage + 1, 15)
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
                mon.tox_stage = 0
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
                if not a.transformed:
                    a.species_before, a.pp_before = a.species, list(a.pp)
                a.species = b_.species
                a.transformed = True
        elif typ == "detailschange":
            mon = self._mon(parts[1])
            if mon is not None:
                mon.species = self._shown_species(self._side_of(parts[1]), mon, parts[2])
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
            r = self.state_ref(parts[1])
            self.last_mover = r
            if r >= 0 and P.to_id(parts[2]) in STALL_MOVES:
                self.mons[r // 4][r % 4].stall_left = 0
            frm = next((x for x in tags if x.startswith("[from]")), "")
            if r >= 0 and (not frm or "lockedmove" in frm):
                mon = self.mons[r // 4][r % 4]
                mid = I.moves.get(P.to_id(parts[2]), 0)
                mon.last_move = mid
                if r // 4 == self.p and not frm and mid in list(self.team["moves"][self.p, mon.sheet]):
                    j = list(self.team["moves"][self.p, mon.sheet]).index(mid)
                    mon.pp[j] = max(0, mon.pp[j] - 1 - self._pressure(parts, tags))
        elif typ == "cant":
            mon = self._mon(parts[1])
            if mon is not None and len(parts) > 2 and P.to_id(parts[2]) == "recharge":
                mon.vol.pop(I.conds["mustrecharge"], None)
        elif typ == "-mustrecharge":
            mon = self._mon(parts[1])
            if mon is not None:
                mon.vol[I.conds["mustrecharge"]] = 1
        elif typ in ("-start", "-end", "-activate"):
            self._on_volatile(typ, parts, tags)
        elif typ == "-ability" and len(parts) > 2 and P.to_id(parts[2]) == "pressure":
            r = self.ref_of(parts[1])
            if r >= 0:
                self.pressure.add(r)
        elif typ == "-weather":
            w = P.to_id(parts[1])
            if w == "none":
                self.weather, self.weather_el = 0, 0
            elif "[upkeep]" not in tags:
                self.weather, self.weather_el = I.conds.get(WEATHER_ALIAS.get(w, w), 0), 0
                self._set_source("w", tags)
        elif typ == "-fieldstart":
            k, name = P.from_effect(parts[1])
            c = I.conds.get(name, 0)
            if c:
                kind = self._cond_kind(c)
                if kind == "TERRAIN":
                    self.terrain, self.terrain_el = c, 0
                    self._set_source("t", tags)
                elif kind == "PW":
                    self.pw[c] = 0
        elif typ == "-fieldactivate":                    # Fairy Lock: a pseudo-weather shown by -fieldactivate
            k, name = P.from_effect(parts[1])
            c = I.conds.get(name, 0)
            if c and self._cond_kind(c) == "PW":
                self.pw[c] = 0
        elif typ == "-fieldend":
            k, name = P.from_effect(parts[1])
            c = I.conds.get(name, 0)
            if c == self.terrain:
                self.terrain, self.terrain_el = 0, 0
            self.pw.pop(c, None)
        elif typ == "-sidestart":
            s = 0 if parts[1].startswith("p1") else 1
            k, name = P.from_effect(parts[2])
            c = I.conds.get(name, 0)
            if c and self._cond_kind(c) == "SIDE":
                self.side_cond[s][c] = 0
                self._set_source((s, c), tags)
        elif typ == "-singleturn":
            k, name = P.from_effect(parts[2])
            if name in STALL_SHOWN:                     # the user of a successful Protect-like gets 'stall' (dur 2)
                mon = self._mon(parts[1])
                if mon is not None:
                    mon.stall_left = 2
            # Wide Guard / Quick Guard (/ Crafty Shield, Mat Block) are one-turn side conditions shown by '-singleturn'
            k, name = P.from_effect(parts[2])
            c = I.conds.get(name, 0)
            if c and self._cond_kind(c) == "SIDE":
                s = self._side_of(parts[1])
                self.side_cond[s][c] = 0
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
            if self.weather:
                self.weather_el += 1
            if self.terrain:
                self.terrain_el += 1
            for c in list(self.pw):
                self.pw[c] += 1
                if self.pw[c] >= int(I.cond_duration[c]) > 0:   # e.g. Fairy Lock ends without a line
                    self.pw.pop(c)
            for s in range(2):
                for c in list(self.side_cond[s]):
                    self.side_cond[s][c] += 1
                    if c in self._single_turn and self.side_cond[s][c] >= max(int(I.cond_duration[c]), 1):
                        self.side_cond[s].pop(c)                         # ends silently
            for s in range(2):
                for mon in self.mons[s]:
                    mon.stall_left = max(mon.stall_left - 1, 0)
        elif typ == "turn":
            self.turn = int(parts[1])
            for s in range(2):
                for k, b in enumerate(self.active[s]):
                    mon = self.shadow[s].get(k) or (self.mons[s][b] if b >= 0 else None)
                    if mon is not None and not mon.fainted:
                        mon.active_turns += 1
            self.last_mover = -1

    def _on_volatile(self, typ, parts, tags):
        """Public volatiles (vgcjax/env/obs.py VOL_PUBLIC) from '-start' / '-end' lines; partial trapping starts with
        '-activate|mon|move: Wrap' and ends with '-end|mon|Wrap|[partiallytrapped]'."""
        I = self._I
        mon = self._mon(parts[1]) if len(parts) > 1 else None
        if mon is None or len(parts) < 3:
            return
        k, name = P.from_effect(parts[2])
        if typ == "-activate":
            if name in TRAP_MOVES:
                mon.vol[I.conds["partiallytrapped"]] = 1
            return
        if "[partiallytrapped]" in tags:
            name = "partiallytrapped"
        if typ == "-start":
            if name.startswith("perish") and name[6:].isdigit():
                mon.vol[I.conds["perishsong"]] = int(name[6:])
                return
            if name.startswith("stockpile") and name[9:].isdigit():
                name = "stockpile"
            if name in VOL_SET:
                mon.vol[I.conds[name]] = 1
        else:
            if name.startswith("perish"):
                name = "perishsong"
            if name in VOL_SET:
                mon.vol.pop(I.conds[name], None)

    def _cond_kind(self, c: int) -> str:
        ids = self._I.ids
        for kind in ids.COND_KINDS:
            lo, hi = getattr(ids, f"{kind}_BASE", None), getattr(ids, f"{kind}_END", None)
            if lo is not None and lo <= c < hi:
                return kind
        if c in (ids.COND_ELECTRICTERRAIN, ids.COND_GRASSYTERRAIN, ids.COND_MISTYTERRAIN, ids.COND_PSYCHICTERRAIN):
            return "TERRAIN"
        return ""

    def _pressure(self, parts, tags) -> int:
        """Extra PP an own move loses to Pressure (PS battle-actions.ts useMove: one per pressure target that is a
        foe with Pressure; sim/pokemon.ts getMoveTargets): the foes the line targets ([spread] slots, else the
        target), counted when their Pressure has been shown."""
        if any(t.startswith("[notarget]") for t in tags):
            return 0
        spread = next((t for t in tags if t.startswith("[spread]")), "")
        foe = "p2" if self.p == 0 else "p1"
        if spread:
            idents = [f"{x.strip()}" for x in spread[8:].split(",") if x.strip().startswith(foe)]
            refs = [self.o * 4 + self.active[self.o]["ab".index(x[2])] for x in idents if len(x) > 2 and x[2] in "ab"]
        else:
            tgt = parts[3] if len(parts) > 3 else ""
            refs = [self.ref_of(tgt)] if tgt.startswith(foe) else []
        return sum(1 for r in refs if r >= 0 and r in self.pressure)

    def _set_source(self, key, tags):
        """The effect's source (08 §4.4): the [of] mon of the start line, else the user of the last |move| line; with
        the own source's item at that moment (whether it set the effect with an extender)."""
        of = next((x for x in tags if x.startswith("[of]")), "")[5:].strip()
        src = self.state_ref(of) if of else self.last_mover
        item = 0
        if src >= 0 and src // 4 == self.p and src % 4 < len(self.mons[self.p]):
            mon = self.mons[self.p][src % 4]
            item = mon.item
            if not self._own_ordered and mon.sheet >= 0:     # lead switch-ins, before the first request
                item = int(self.team["item"][self.p, mon.sheet])
        self.src[key] = (src, item)

    def _known_item(self, src: int, own_item: int):
        """The source's item as the observer knows it (None: unknown): own mons exactly (at the start line), the
        opponent's sheet item with open sheets, or once revealed in battle (revealed.py, closed sheets)."""
        if src < 0:
            return None
        s, b = src // 4, src % 4
        if s == self.p:
            return own_item
        if b >= len(self.mons[s]) or self.mons[s][b].sheet < 0:
            return None
        sh = self.mons[s][b].sheet
        if not self.closed:
            return int(self.team["item"][s, sh])
        rv = self.revealed()
        it = int(rv["item"][s, sh]) if rv is not None else 0
        return it or None

    def counter(self, c: int, elapsed: int, key=None) -> int:
        """Turns left as observe shows a timed effect to this observer (08 §4.4): the true remainder D - elapsed
        when it knows the source's item (D = 8 with the matching extender, else base), else the default countdown
        base - elapsed while the base duration runs, then 8 - elapsed; 0 for an effect without a duration."""
        base = int(self._I.cond_duration[c]) if 0 < c < len(self._I.cond_duration) else 0
        if base <= 0:
            return 0
        src, own_item = self.src.get(key, (-1, 0))
        item = self._known_item(src, own_item)
        if item is not None:
            ext = EXTENDER.get(self._I.ids.CONDITIONS[c])
            d = EXTENDED if ext and item == self._I.items.get(ext, -1) else base
            return max(d - elapsed, 0)
        return base - elapsed if elapsed < base else max(EXTENDED - elapsed, 0)

    def _shown_species(self, s: int, mon: Mon, details: str) -> int:
        """Species of a details line: the opponent's as shown (Greninja-Bond reads 'Greninja': 08 §4.4); the own
        side's true forme (the sheet's, when PS names only its base species)."""
        sp = species_of_details(details)
        if s == self.p:
            sp = forme_of(sp, self.sheet_species[s][mon.sheet])
        return self._I.species.get(sp, mon.species)

    def _on_replace(self, parts):
        """'|replace|pNx: Zoroark|details': Illusion ended. Opponent: the battle state shown on the disguise's row
        moves to the Zoroark's own row (registered by feed), and the disguise reverts to what it was before that
        switch-in (unrevealed if it had never been seen itself). Own side: names / slots already follow the Zoroark."""
        s = self._side_of(parts[1])
        k = self._slot(parts[1])
        name = parts[1].split(": ", 1)[1]
        nb = self.names[s].get(name)
        if s == self.p or nb is None or k < 0:
            return
        ob = self.active[s][k]
        if ob < 0 or ob == nb:
            return
        shown, real = self.mons[s][ob], self.mons[s][nb]
        for key in Mon.BATTLE:
            v = getattr(shown, key)
            setattr(real, key, list(v) if isinstance(v, list) else v)
        real.species = self._shown_species(s, real, parts[2])
        shadow = self.shadow[s].pop(1 - k, None)          # the real disguise is active in the other slot
        before = shadow or self.pre_switch.get((s, ob))
        if before is not None:
            self.mons[s][ob] = before
            before.is_active = shadow is not None
        self.active[s][k] = nb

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
                m.transformed[s, b] = mon.transformed
                if s == self.p and mon.sheet >= 0:      # observe recomputes own stats from species / SP / nature
                    m.nature[s, b] = self.team["nature"][s, mon.sheet]
                m.pp[s, b] = mon.pp
                m.move_ids[s, b] = self.team["moves"][s, mon.sheet]
                m.previously_switched_in[s, b] = min(mon.switched_in, 127)
                vb = [0] * m.vol_bits.shape[-1]
                vol = dict(mon.vol)
                if mon.stall_left > 0:
                    vol[self._I.conds["stall"]] = 1
                for c, v in vol.items():
                    kk = c - self._I.ids.VOL_BASE
                    vb[kk // 32] |= 1 << (kk % 32)
                    if c == self._I.conds["perishsong"]:
                        m.vol_dur[s, b, kk] = v
                m.vol_bits[s, b] = np.asarray(vb, np.uint64).astype(np.uint32)
                if mon.tox_stage:
                    m.status_state[s, b, TOX_STAGE_SLOT] = mon.tox_stage
            sd.active[s] = [-1 if k in self.shadow[s] else b for k, b in enumerate(self.active[s])]
            sd.ps_order[s] = self.ps_order[s]
            sd.pokemon_left[s] = self.pokemon_left[s]
            sd.total_fainted[s] = self.total_fainted[s]
            sd.mega_used[s] = self.mega_used[s]
            bits = 0
            ids = self._I.ids
            for c, el in self.side_cond[s].items():
                k = c - ids.SIDE_BASE
                bits |= 1 << k
                sd.side_cond_state[s, k, 0] = self.counter(c, el, (s, c))  # side_cond_ext 0: shown as is
            sd.side_cond_bits[s] = bits
        f.weather[...] = self.weather
        f.weather_state[0] = self.counter(self.weather, self.weather_el, "w") if self.weather else 0
        f.terrain[...] = self.terrain
        f.terrain_state[0] = self.counter(self.terrain, self.terrain_el, "t") if self.terrain else 0
        bits = 0
        for c, el in self.pw.items():
            k = c - self._I.ids.PW_BASE
            bits |= 1 << k
            f.pw_state[k, 0] = max(int(self._I.cond_duration[c]) - el, 0)   # constant durationCallbacks: exact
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

    def board(self, step_start: int = 0):
        """The public engine board Bo1 belief updates read (vgcjax/agent/tracker.py belief_step; arena/policy/belief.py):
        state() plus the per-mon fields the damage calculator and action speed read that observe does not: species
        types and weight, started actives, the own side's base ability / nature / SPs / max PP (exact, from the
        request and the uploaded team). The opponent's hidden fields stay placeholders: belief_step's public_board
        replaces them with the belief's MAP set before any likelihood. events.step_start = the record count at the
        previous decision (the records since then are the decision's evidence)."""
        st = self.state()
        I = self._I
        m = st.mons
        for s in range(2):
            for b, mon in enumerate(self.mons[s][:4]):
                m.types[s, b] = I.species_types[mon.species]
                m.weight_hg[s, b] = I.species_weight_hg[mon.species]
                m.is_started[s, b] = mon.is_active
                m.base_species[s, b] = self.team["species"][s, mon.sheet] if mon.sheet >= 0 else mon.species
                if s == self.p:
                    m.base_ability[s, b] = mon.base_ability or mon.ability
                    m.ability_state_of[s, b] = mon.ability
                    if mon.sheet >= 0:
                        m.nature[s, b] = self.team["nature"][s, mon.sheet]
                        m.sp[s, b] = self.team["sp"][s, mon.sheet]
                    mv = m.move_ids[s, b].astype(np.int64)
                    m.maxpp[s, b] = np.where(mv > 0, I.move_pp[mv], 0)
        st.events.step_start[...] = step_start
        return st

    def push_board(self):
        """Keep the board of this decision point (every request, wait included: a training decision state either
        way) for the belief updates; agent.py consumes them in order."""
        n = len(self.records)
        self.boards.append((self.board(self._board_count), n))
        self._board_count = n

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
