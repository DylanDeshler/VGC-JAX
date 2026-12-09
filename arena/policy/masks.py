"""Request JSON -> legal-action masks in the engine's action layout, and the request's legal choice strings.

Layout (vgcjax/battle/requests.py, vgcjax/env/api.py legal_masks): per slot a = 6*m + 2*t + mega (a < 24), 24 + b =
switch to brought index b, 28 = pass; joint = slot0 * 29 + slot1; preview = index into PREVIEW_ORDERS (the 360
ordered 4-of-6 picks), restricted to the canonical subset (leads ascending, bench ascending; leads ascending only when
the own sheet has an Illusion mon: vgcjax/env/actions.py preview_mask).

`request_masks` is the request-side port of the engine's masks (requests.py move_slot_mask / switch_side_masks),
reading only what PS puts in the request (oracle/lib/player.js legalOptions is the reference reader):
  move slot   fainted or commanding -> pass only; a move not `disabled`, its targets by target type (t0 = foe a /
              self-side default, t1 = foe b, t2 = ally: requests.py target_mask), Mega variants when the request
              offers canMegaEvo; a locked move (one move, no target, or Struggle) -> action 0 only; switches to the
              bench unless trapped or maybeTrapped (the engine masks a hidden trap, requests.py trapped
              == 2, and that stays (decided with the obs-leak fix): the client masks every possible hidden trap
              the same way; in the oracle battles every maybeTrapped request was a real trap)
  switch      forceSwitch slots pick a healthy bench mon (a reviving slot a fainted one); a forced slot may pass only
              when the bench is short; exactly min(forced, bench) + reviving slots switch (pair_ok)
  pair        move phase: at most one Mega, no two switches to the same mon
`legal_choices` enumerates oracle/lib/player.js legalOptions + jointOk as PS choice strings, minus maybeTrapped
switches (the parity check in arena/runners/policy_runner.py compares it with the masks through
vgcjax/interop/ps_choice.py to_ps_choice). numpy only.
"""
from __future__ import annotations

import itertools

import numpy as np

NA = 29
NEEDS_TARGET = {"normal", "any", "adjacentAlly", "adjacentFoe", "adjacentAllyOrSelf"}
PREVIEW_ORDERS = np.array(list(itertools.permutations(range(6), 4)), np.int8)
CANONICAL = np.array([(o[0] < o[1]) and (o[2] < o[3]) for o in PREVIEW_ORDERS], bool)
LEADS_ASC = np.array([o[0] < o[1] for o in PREVIEW_ORDERS], bool)


def fainted(mon: dict) -> bool:
    return str(mon.get("condition", "")).endswith(" fnt") or str(mon.get("condition", "")) == "0"


def target_ts(target: str | None) -> list[int]:
    """Legal t (0..2) for a move target type (requests.py target_mask)."""
    t0 = target != "adjacentAlly"
    t1 = target in ("normal", "any", "adjacentFoe")
    t2 = target in ("normal", "any", "adjacentAlly", "adjacentAllyOrSelf")
    return [t for t, ok in enumerate((t0, t1, t2)) if ok] if target in NEEDS_TARGET else [0]


def is_locked(act: dict) -> bool:
    moves = act.get("moves") or []
    return len(moves) == 1 and ("target" not in moves[0] or moves[0].get("id") == "struggle")


def phase_of(req: dict) -> str:
    if not req or req.get("wait"):
        return "wait"
    if req.get("teamPreview"):
        return "preview"
    if req.get("forceSwitch"):
        return "switch"
    return "move"


def request_masks(req: dict, brought_of_pos, illusion_on_sheet: bool = False):
    """{'slot': bool[2, 29], 'pair_ok': bool[29, 29], 'preview': bool[360]} for one side's request.
    brought_of_pos[j]: brought index b of request.side.pokemon[j] (PS position j)."""
    slot = np.zeros((2, NA), bool)
    pair = np.ones((NA, NA), bool)
    preview = np.zeros(360, bool)
    ph = phase_of(req)
    a = np.arange(NA)
    is_sw = (a >= 24) & (a < 28)
    same_sw = is_sw[:, None] & is_sw[None, :] & (a[:, None] == a[None, :])
    is_mega = (a < 24) & (a % 2 == 1)
    pair_move = ~(is_mega[:, None] & is_mega[None, :]) & ~same_sw
    if ph in ("preview", "wait"):                       # requests.py side_masks: pass-only slots, move-phase pairs
        if ph == "preview":
            preview = (LEADS_ASC if illusion_on_sheet else CANONICAL).copy()
        slot[:, 28] = True
        return dict(slot=slot, pair_ok=pair_move, preview=preview)
    mons = req["side"]["pokemon"]
    bench = [j for j, p in enumerate(mons) if not p.get("active") and not fainted(p)]
    if ph == "switch":
        flags = list(req["forceSwitch"]) + [False] * (2 - len(req["forceSwitch"]))
        rv = [bool(flags[i] and i < len(mons) and mons[i].get("reviving")) for i in range(2)]
        nf = sum(1 for i in range(2) if flags[i] and not rv[i])
        nb = len(bench)
        for i in range(2):
            if rv[i]:
                for j, p in enumerate(mons):
                    if fainted(p):
                        slot[i, 24 + brought_of_pos[j]] = True
            elif flags[i]:
                for j in bench:
                    slot[i, 24 + brought_of_pos[j]] = True
                slot[i, 28] = nb < nf
            else:
                slot[i, 28] = True
        ns = min(nf, nb) + sum(rv)
        nsw = is_sw[:, None].astype(int) + is_sw[None, :].astype(int)
        pair = ~same_sw & (nsw == ns)
        return dict(slot=slot, pair_ok=pair, preview=preview)
    for i, act in enumerate((req.get("active") or [])[:2]):
        mon = mons[i] if i < len(mons) else {}
        if not mon or fainted(mon) or mon.get("commanding"):
            slot[i, 28] = True
            continue
        if is_locked(act):
            slot[i, 0] = True
        else:
            mega = bool(act.get("canMegaEvo"))
            for mi, mv in enumerate((act.get("moves") or [])[:4]):
                if mv.get("disabled"):
                    continue
                for t in target_ts(mv.get("target")):
                    slot[i, 6 * mi + 2 * t] = True
                    if mega:
                        slot[i, 6 * mi + 2 * t + 1] = True
        # maybeTrapped (a foe may have an unrevealed trapping ability): no switches, as the engine masks a hidden trap
        # (requests.py trapped == 2). PS would answer a switch from a real trap with [Unavailable choice]
        if not act.get("trapped") and not act.get("maybeTrapped"):   # a locked move comes with trapped: true
            for j in bench:
                slot[i, 24 + brought_of_pos[j]] = True
    for i in range(len(req.get("active") or []), 2):
        slot[i, 28] = True
    return dict(slot=slot, pair_ok=pair_move, preview=preview)


def joint_legal(m) -> np.ndarray:
    """bool[841] legal joint actions of request_masks output."""
    return (m["slot"][0][:, None] & m["slot"][1][None, :] & m["pair_ok"]).reshape(NA * NA)


# ------------------------------------------------------------------------------- oracle/lib/player.js legalOptions
def _target_locs(target, slot):
    me, ally = -(slot + 1), -(2 - slot)
    return {"normal": [1, 2, ally], "any": [1, 2, ally], "adjacentFoe": [1, 2], "adjacentAlly": [ally],
            "adjacentAllyOrSelf": [me, ally]}.get(target, [None])


def legal_options(req: dict) -> dict:
    """player.js legalOptions: {'kind', 'slots': per-slot option strings, ...}."""
    if req.get("wait"):
        return {"kind": "wait"}
    mons = req["side"]["pokemon"]
    if req.get("teamPreview"):
        return {"kind": "team", "size": req.get("maxChosenTeamSize") or len(mons), "n": len(mons)}
    bench = [i + 1 for i, p in enumerate(mons) if not p.get("active") and not fainted(p)]
    if req.get("forceSwitch"):
        fs = req["forceSwitch"]
        reviving = [bool(must and i < len(mons) and mons[i].get("reviving")) for i, must in enumerate(fs)]
        forced = sum(1 for i, must in enumerate(fs) if must and not reviving[i])
        pass_ok = len(bench) < forced
        slots = []
        for i, must in enumerate(fs):
            if not must:
                slots.append(["pass"])
            elif reviving[i]:
                slots.append([f"switch {j + 1}" for j, p in enumerate(mons) if fainted(p)])
            else:
                slots.append([f"switch {j}" for j in bench] + (["pass"] if pass_ok or not bench else []))
        return {"kind": "switch", "slots": slots, "mustSwitch": min(forced, len(bench)) + sum(reviving)}
    slots = []
    for i, act in enumerate(req["active"]):
        mon = mons[i] if i < len(mons) else None
        if not mon or fainted(mon) or mon.get("commanding"):
            slots.append(["pass"])
            continue
        opts = []
        for mi, m in enumerate(act["moves"]):
            if m.get("disabled"):
                continue
            locs = _target_locs(m.get("target"), i) if m.get("target") in NEEDS_TARGET else [None]
            for loc in locs:
                base = f"move {mi + 1}" + ("" if loc is None else f" {loc}")
                opts.append(base)
                if act.get("canMegaEvo"):
                    opts.append(base + " mega")
        if not act.get("trapped") and not act.get("maybeTrapped"):    # player.js offers them; see request_masks
            opts += [f"switch {j}" for j in bench]
        slots.append(opts)
    return {"kind": "move", "slots": slots}


def joint_ok(choices, lo) -> bool:
    sw = [c for c in choices if c.startswith("switch")]
    if len(set(sw)) != len(sw):
        return False
    if sum(1 for c in choices if c.endswith(" mega")) > 1:
        return False
    if lo.get("kind") == "switch" and len(sw) != lo["mustSwitch"]:
        return False
    return True


def legal_choices(req: dict) -> list[str]:
    """Every joint choice string legalOptions + jointOk allow (oracle/lib/policy.js jointChoices)."""
    lo = legal_options(req)
    if lo["kind"] in ("wait", "team"):
        return []
    out = []
    for combo in itertools.product(*lo["slots"]):
        if joint_ok(combo, lo):
            out.append(", ".join(combo))
    return out


def canonical_choice(s: str) -> str:
    """Normalise a choice string for set comparisons ('+1' -> '1', 'skip' -> 'pass')."""
    parts = []
    for p in s.split(","):
        toks = p.strip().split()
        toks = [t.lstrip("+") if t.lstrip("+-").isdigit() else t for t in toks]
        parts.append(" ".join(toks).replace("skip", "pass"))
    return ", ".join(parts)
