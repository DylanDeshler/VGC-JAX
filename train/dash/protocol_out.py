"""Engine PublicEvents records -> Pokemon Showdown protocol lines: the inverse of oracle/lib/protocol.js `reduce` (design
13, Playback). No JAX: the dashboard server imports it.

Records are dicts {kind, actor, target, move, v1, v2, flags} in the decoded form both sides of the PublicEvents
conformance test use (harness/events.py engine_events; oracle trace `events`): kinds by name, effect / move / species
fields as PS ids ('' = none). `decode` turns the engine's raw i16 rows into that form (harness/events.py
engine_events, re-implemented without the JAX import; tests/unit/test_protocol_out.py checks they agree).

Refs (side*4 + brought index) print as PS idents `p<side+1><pos>: <Name>`, Name from the team sheet (names[side][b]);
pos (a / b) comes from `Tracker` (leads, then switches into the slot a fainted / switching-out mon left) and is cosmetic:
the reducer reads the side and the name only. Every line reduces back to its record (round trip through reduce() on
oracle-generated battles: tests/unit/test_protocol_out.py); where a record keeps no PS detail (a switch's level /
gender, a mega's species line) the line carries what PS would print as far as the record knows. `battle_header` adds
the synthetic |player| |teamsize| |gen| |gametype| |poke| |teampreview| lines, `|start|` and `|win|` / `|tie|`.
"""
from __future__ import annotations

from vgcjax.data import ids

from train.dash import dex

# == vgcjax.battle.events (KINDS, EFFECT_KINDS, flag bits); tests/unit/test_protocol_out.py asserts equality
KINDS = ("NONE", "SWITCH", "MOVE", "DAMAGE", "HEAL", "CRIT", "SUPEREFFECTIVE", "RESISTED", "IMMUNE", "MISS", "FAIL",
         "BOOST", "FAINT", "HITCOUNT", "OHKO", "TURN", "ACTIVATE", "STATUS", "CURESTATUS", "CANT", "START", "END",
         "SINGLETURN", "SIDESTART", "SIDEEND", "FIELDSTART", "FIELDEND", "WEATHER", "ABILITY", "ITEM", "BLOCK",
         "SETBOOST", "ENDITEM", "MEGA", "DETAILSCHANGE", "CLEARALLBOOST", "PREPARE", "MUSTRECHARGE", "FIELDACTIVATE",
         "SINGLEMOVE", "CLEARNEGATIVEBOOST", "FORMECHANGE", "TRANSFORM", "COPYBOOST", "SWAP", "ZBROKEN", "REPLACE",
         "SETHP", "CLEARBOOST")
EFFECT_KINDS = ("DAMAGE", "HEAL", "STATUS", "CURESTATUS", "CANT", "FAIL", "ACTIVATE", "START", "END", "SINGLETURN",
                "SIDESTART", "SIDEEND", "FIELDSTART", "FIELDEND", "WEATHER", "ABILITY", "ITEM", "IMMUNE", "BLOCK",
                "SETBOOST", "ENDITEM", "MEGA", "FIELDACTIVATE", "SINGLEMOVE", "FORMECHANGE", "TRANSFORM", "COPYBOOST",
                "SWAP", "SETHP")
F_DRAG = 1
F_MISS, F_NOTARGET, F_SPREAD, F_STILL = 1, 2, 4, 8
F_RECOIL, F_FROM, F_DRAIN = 1, 2, 1
F_LEVITATE, F_OHKO = 1, 2
F_HEAL, F_FAILSTATUS, F_FAIL_UNBOOST = 1, 2, 4
F_UNBOOST = 1
F_FROM_MOVE, F_FROM_ABILITY, F_FROM_ITEM = 1, 2, 4
F_FATIGUE = 8
F_MSG, F_SILENT, F_FROM_MOVE_CURE = 1, 2, 4
F_BOOST = 1
F_SETHP_SILENT = 1
F_EAT, F_WEAKEN = 1, 2
F_UPKEEP = 1
STATS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")


# ------------------------------------------------------------------------------------------------------------ decode
def effect_name(e: int) -> str:
    """EffectId -> PS id string ('' for none); == harness/events.py effect_name."""
    for base, lst in ((ids.COND_BASE, ids.CONDITIONS), (ids.ITEM_BASE, ids.ITEMS), (ids.ABILITY_BASE, ids.ABILITIES),
                      (ids.MOVE_BASE, ids.MOVES)):
        if base <= e < base + len(lst) - 1:
            return lst[e - base + 1]
    return ""


def decode(row) -> dict:
    """One raw engine record [t, kind, actor, target, move, v1, v2, flags] -> the decoded dict (+ 't'); mirrors
    harness/events.py engine_events (the conformance test's engine side)."""
    t, kind, actor, target, move, v1, v2, flags = (int(x) for x in row)
    name = KINDS[kind] if 0 <= kind < len(KINDS) else f"K{kind}"
    mv = effect_name(move) if name in EFFECT_KINDS else (ids.MOVES[move] if 0 < move < len(ids.MOVES) else "")
    if name == "START" and mv == "perishsong":
        mv, v2 = f"perish{v2}", 0
    if name == "START" and mv == "stockpile" and v2 > 0:
        mv, v2 = f"stockpile{v2}", 0
    if name == "START" and v2 == 1 and mv in ("doubleshock", "burnup", "soak", "protean", "libero", "magicpowder"):
        mv, v2 = "typechange", 0
    if name in ("START", "END") and mv == "supremeoverlord" and v2 > 0:
        mv, v2 = f"fallen{v2}", 0
    if name == "DAMAGE" and mv == "disguise":
        mv = "pokemonmimikyubusted"
    if name == "CANT" and mv == "mustrecharge":
        mv = "recharge"
    if name in ("DETAILSCHANGE", "FORMECHANGE", "REPLACE"):
        v1 = ids.SPECIES[v1] if 0 < v1 < len(ids.SPECIES) else ""
    if name in ("STATUS", "CURESTATUS", "START", "END", "WEATHER", "ITEM", "IMMUNE", "FAIL"):
        v1 = effect_name(v1) if v1 >= 0 else ""
    return dict(kind=name, actor=actor, target=target, move=mv, v1=v1, v2=v2, flags=flags, t=t)


def decode_step(ev_rec, ev_n, ne: int = 64) -> tuple[list[dict], bool]:
    """The records one env step wrote (StepStats ev_rec [NE, 8], ev_n) -> (decoded records, overflowed)."""
    n = int(ev_n)
    return [decode(ev_rec[i]) for i in range(min(n, ne))], n > ne


# ------------------------------------------------------------------------------------------------------------ lines
class Tracker:
    """Field positions for idents (cosmetic: p1a / p1b). active[side] = [ref in slot a, ref in slot b]."""

    def __init__(self):
        self.active = [[0, 1], [4, 5]]                 # leads: brought 0 / 1 (PS: the first two of the brought order)
        self.out = [set(), set()]                      # fainted refs still holding their slot
        self.last_mover = [None, None]
        self.hint = [None, None]                       # true positions at the next decision board (replay.py)

    def set_active(self, side: int, refs):
        self.active[side] = list(refs)

    def pos(self, ref: int) -> str:
        s = ref // 4
        if ref in self.active[s]:
            return "ab"[self.active[s].index(ref)]
        return ""

    def observe(self, rec: dict):
        k, a = rec["kind"], rec["actor"]
        if a is None or a < 0 or k in ("SIDESTART", "SIDEEND"):
            return
        s = a // 4
        if k == "FAINT":
            self.out[s].add(a)
        elif k == "MOVE":
            self.last_mover[s] = a
        elif k == "SWAP":
            if a in self.active[s]:
                self.active[s].reverse()
        elif k == "SWITCH" and a not in self.active[s]:
            slots = self.active[s]
            # mid-turn (U-turn, Eject Button ...): the slot of the side's last mover this step; else (a replacement
            # step after faints) the slot a fainted mon left; else an empty slot / slot a
            # the engine's record has no position: the next decision board's true slots decide when the switched-in
            # mon is still active there (a double replacement after faints: guessing put ~half in the wrong slot)
            h = self.hint[s]
            j = h.index(a) if h is not None and a in h else None
            lm = self.last_mover[s]
            if j is None:
                j = slots.index(lm) if lm in slots and lm not in self.out[s] else None
            if j is None:
                j = next((i for i, r in enumerate(slots) if r is None or r in self.out[s]), 0)
            if slots[j] is not None:
                self.out[s].discard(slots[j])
            slots[j] = a


def _hp(pct, colour) -> str:
    pct = int(pct)
    if pct <= 0:
        return "0 fnt"
    suffix = ("y" if colour == 1 else "") if pct == 20 else ("g" if colour == 1 else "") if pct == 50 else ""
    return f"{pct}/100{suffix}"


def _from_display(eid: str) -> str:
    """'[from] ...' text for an effect whose kind does not change the reduced record."""
    k = dex.effect_kind(eid)
    if k == "item":
        return f"item: {dex.item(eid)}"
    if k == "ability":
        return f"ability: {dex.ability(eid)}"
    if k == "move":
        return f"move: {dex.move(eid)}"
    return dex.effect(eid) if eid else ""


def _effect_display(eid: str) -> str:
    """An effect argument (-activate / -start / -singleturn ...): 'move: X' / 'ability: X' / 'item: X' or the name."""
    return _from_display(eid)


class Writer:
    """Records -> protocol lines for one battle. names[side][b]: the PS name (nickname or species name) of side's
    brought mon b; species[side][b]: its species id (DETAILS of switch lines)."""

    def __init__(self, names, species=None, players=("p1", "p2")):
        self.names = names
        self.species = species
        self.players = players
        self.tr = Tracker()

    def ident(self, ref, with_pos=True) -> str:
        if ref is None or ref < 0 or ref >= 8:
            return ""
        s, b = ref // 4, ref % 4
        try:
            name = self.names[s][b]
        except (IndexError, TypeError):
            return ""
        if not name:
            return ""
        pos = self.tr.pos(ref) if with_pos else ""
        return f"p{s + 1}{pos}: {name}"

    def details(self, ref) -> str:
        s, b = ref // 4, ref % 4
        sp = self.species[s][b] if self.species else ""
        return dex.species(sp) if sp else (self.names[s][b] if self.names else "")

    def line(self, r: dict) -> str | None:
        """One record -> one protocol line (None for kinds with no line)."""
        k, a, t, mv, v1, v2, fl = (r["kind"], r["actor"], r["target"], r.get("move") or "", r.get("v1", 0),
                                   r.get("v2", 0), int(r.get("flags", 0) or 0))
        A = lambda: self.ident(a)  # noqa: E731
        T = lambda: self.ident(t)  # noqa: E731
        parts: list
        if k == "SWITCH":
            self.tr.observe(r)
            parts = ["drag" if fl & F_DRAG else "switch", A(), self.details(a), _hp(v1, v2)]
            if mv and not fl & F_DRAG:
                parts.append(f"[from] {dex.effect(mv)}")          # reduce() toIDs the whole tag text
            return "|" + "|".join(parts)
        self.tr.observe(r)
        if k == "MOVE":
            parts = ["move", A(), dex.move(mv) if mv else "", T()]
            if fl & F_MISS:
                parts.append("[miss]")
            if fl & F_NOTARGET:
                parts.append("[notarget]")
            if fl & F_STILL:
                parts.append("[still]")
            if fl & F_SPREAD:
                slots = [f"p{i // 2 + 1}{'ab'[i % 2]}" for i in range(4) if int(v1) >> i & 1]
                parts.append("[spread] " + ",".join(slots))
        elif k in ("DAMAGE", "HEAL"):
            parts = ["-damage" if k == "DAMAGE" else "-heal", A(), _hp(v1, v2)]
            if k == "DAMAGE" and fl == F_RECOIL:
                parts.append("[from] Recoil")
            elif k == "HEAL" and fl == F_DRAIN:
                parts.append("[from] drain")
            elif fl == F_FROM:
                parts.append(f"[from] {_from_display(mv)}")
            if t is not None and t >= 0 and fl != F_FROM:
                parts.append(f"[of] {T()}")
        elif k == "CRIT":
            parts = ["-crit", A()]
        elif k in ("SUPEREFFECTIVE", "RESISTED"):
            parts = ["-supereffective" if k == "SUPEREFFECTIVE" else "-resisted", A()]
            if v1:
                parts.append(str(v1))
        elif k == "IMMUNE":
            parts = ["-immune", A()]
            if mv:
                parts.append(dex.effect(mv))
            if fl & F_LEVITATE:
                parts.append("[from] ability: Levitate")
            elif v1:
                parts.append(f"[from] ability: {dex.ability(v1)}")
            if fl & F_OHKO:
                parts.append("[ohko]")
        elif k == "MISS":
            parts = ["-miss", A(), T()]
        elif k == "FAIL":
            parts = ["-fail", A()]
            if fl & F_FAIL_UNBOOST:
                parts.append("unboost")
                if isinstance(v2, int) and 0 <= v2 < len(STATS):
                    parts.append(STATS[v2])
                if v1:
                    parts.append(f"[from] ability: {dex.ability(v1)}")
            elif mv:
                parts.append(_effect_display(mv) if dex.effect_kind(mv) in ("move", "ability", "item") else mv)
            elif fl & F_HEAL:
                parts.append("heal")
        elif k == "CLEARALLBOOST":
            parts = ["-clearallboost"]
        elif k == "CLEARBOOST":
            parts = ["-clearboost", A()]
        elif k == "MEGA":
            parts = ["-mega", A(), self.details(a) if a is not None and a >= 0 else "", dex.item(mv) if mv else ""]
        elif k == "FORMECHANGE":
            parts = ["-formechange", A(), dex.species(v1) if v1 else ""]
            if mv:
                parts.append(f"[from] {_from_display(mv)}")
        elif k in ("TRANSFORM", "COPYBOOST"):
            parts = ["-transform" if k == "TRANSFORM" else "-copyboost", A(), T()]
            if mv:
                parts.append(f"[from] {_from_display(mv)}")
        elif k == "SWAP":
            parts = ["swap", A(), str(v1)]
            if mv:
                parts.append(f"[from] {_from_display(mv)}")
        elif k == "DETAILSCHANGE":
            parts = ["detailschange", A(), dex.species(v1) if v1 else ""]
        elif k == "ENDITEM":
            parts = ["-enditem", A(), dex.item(mv) if mv else ""]
            if fl & F_EAT:
                parts.append("[eat]")
            if fl & F_WEAKEN:
                parts.append("[weaken]")
        elif k == "SETBOOST":
            parts = ["-setboost", A(), STATS[v1] if isinstance(v1, int) and 0 <= v1 < len(STATS) else "", str(v2)]
            if mv:
                parts.append(f"[from] {_from_display(mv)}")
        elif k == "BLOCK":
            parts = ["-block", A(), _effect_display(mv)]
            if t is not None and t >= 0:
                parts.append(f"[of] {T()}")
        elif k == "STATUS":
            parts = ["-status", A(), mv]
            if v1:
                pre = {F_FROM_MOVE: "move: ", F_FROM_ABILITY: "ability: ", F_FROM_ITEM: "item: "}.get(
                    fl & (F_FROM_MOVE | F_FROM_ABILITY | F_FROM_ITEM), "")
                nm = {"move: ": dex.move, "ability: ": dex.ability, "item: ": dex.item}.get(pre, dex.effect)(v1)
                parts.append(f"[from] {pre}{nm}")
        elif k == "CURESTATUS":
            parts = ["-curestatus", A(), mv]
            if fl & F_FROM_MOVE_CURE:
                parts.append(f"[from] move: {dex.move(v1)}" if v1 else "[from] ")
            elif fl & F_SILENT:
                parts.append("[silent]")
            elif fl & F_MSG:
                parts.append("[msg]")
        elif k == "CANT":
            parts = ["cant", A(), _effect_display(mv) if dex.effect_kind(mv) in ("move", "ability", "item") else mv]
        elif k == "BOOST":
            parts = ["-unboost" if fl & F_UNBOOST else "-boost", A(),
                     STATS[v1] if isinstance(v1, int) and 0 <= v1 < len(STATS) else "", str(v2)]
        elif k == "FAINT":
            parts = ["faint", A()]
        elif k == "HITCOUNT":
            parts = ["-hitcount", A(), str(v1)]
        elif k == "OHKO":
            parts = ["-ohko"]
        elif k == "ACTIVATE":
            parts = ["-activate", A(), _effect_display(mv)]
        elif k in ("SIDESTART", "SIDEEND"):
            side = f"p{a + 1}: {self.players[a]}" if a is not None and 0 <= a < 2 else ""
            parts = ["-sidestart" if k == "SIDESTART" else "-sideend", side, _effect_display(mv)]
        elif k in ("FIELDSTART", "FIELDEND"):
            parts = ["-fieldstart" if k == "FIELDSTART" else "-fieldend", _effect_display(mv)]
            if t is not None and t >= 0:
                parts.append(f"[of] {T()}")
        elif k == "ABILITY":
            parts = ["-ability", A(), dex.ability(mv) if mv else ""]
            if fl & F_BOOST:
                parts.append("boost")
        elif k == "ITEM":
            parts = ["-item", A(), dex.item(mv) if mv else ""]
            if fl & F_FROM_ABILITY:
                parts.append(f"[from] ability: {dex.ability(v1)}")
            if t is not None and t >= 0:
                parts.append(f"[of] {T()}")
        elif k == "WEATHER":
            parts = ["-weather", dex.effect(mv) if mv else "none"]
            if fl & F_FROM_ABILITY:
                parts.append(f"[from] ability: {dex.ability(v1)}")
            if a is not None and a >= 0:
                parts.append(f"[of] {A()}")
            if fl & F_UPKEEP:
                parts.append("[upkeep]")
        elif k == "SINGLETURN":
            parts = ["-singleturn", A(), _effect_display(mv)]
        elif k in ("START", "END"):
            parts = ["-start" if k == "START" else "-end", A(), _effect_display(mv)]
            if v1:
                parts.append(f"[from] ability: {dex.ability(v1)}" if fl & F_FROM_ABILITY else f"[from] {dex.effect(v1)}")
            if fl & F_FATIGUE:
                parts.append("[fatigue]")
        elif k == "PREPARE":
            parts = ["-prepare", A(), dex.move(mv) if mv else ""]
        elif k == "MUSTRECHARGE":
            parts = ["-mustrecharge", A()]
        elif k == "FIELDACTIVATE":
            parts = ["-fieldactivate", _effect_display(mv)]
        elif k == "SINGLEMOVE":
            parts = ["-singlemove", A(), _effect_display(mv)]
        elif k == "CLEARNEGATIVEBOOST":
            parts = ["-clearnegativeboost", A()]
        elif k == "ZBROKEN":
            parts = ["-zbroken", A()]
        elif k == "REPLACE":
            parts = ["replace", A(), dex.species(v1) if v1 else ""]
        elif k == "SETHP":
            parts = ["-sethp", A(), _hp(v1, v2)]
            if mv:
                parts.append(f"[from] {_from_display(mv)}")
            if fl & F_SETHP_SILENT:
                parts.append("[silent]")
        elif k == "TURN":
            parts = ["turn", str(v1)]
        else:
            return None
        return "|" + "|".join(str(x) for x in parts)

    def lines(self, records) -> list[str]:
        out = []
        for r in records:
            ln = self.line(r)
            if ln is not None:
                out.append(ln)
        return out

    def end_step(self):
        self.tr.last_mover = [None, None]


def battle_header(players, teams, tier="[Gen 9 Champions] VGC 2026") -> list[str]:
    """Synthetic battle start: players, team sizes, gen / tier / gametype, each sheet's |poke| line, |teampreview|.
    teams[side]: list of species ids (the six sheets)."""
    out = ["|gametype|doubles", "|gen|9", f"|tier|{tier}"]
    for s, name in enumerate(players):
        out.append(f"|player|p{s + 1}|{name}||")
    for s, team in enumerate(teams):
        out.append(f"|teamsize|p{s + 1}|{len([x for x in team if x])}")
    for s, team in enumerate(teams):
        for sp in team:
            if sp:
                out.append(f"|poke|p{s + 1}|{dex.species(sp)}, L50|")
    out += ["|teampreview|4", "|start|"]
    return out


def battle_end(winner: int | None, players) -> list[str]:
    """|win|<player> (winner 0 / 1) or |tie| (None)."""
    return [f"|win|{players[winner]}"] if winner in (0, 1) else ["|tie|"]
