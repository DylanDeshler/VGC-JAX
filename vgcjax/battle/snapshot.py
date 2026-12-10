"""`from_ps_snapshot`: PS serialized battle (State.serializeBattle) -> engine State (07 §7, M2.7).

The only place outside harness/ that parses PS JSON (02 §4.3). Input is the oracle's snapshot payload
{state, ident, turn_state} (oracle/lib/trace.js snapshotOf) plus the battle's team sets. PS Pokemon refs in a
snapshot are position-based: "[Pokemon:p2b]" = side p2, side.pokemon[1] in that snapshot.
"""
from __future__ import annotations

import numpy as np

from vgcjax.battle import state as S
from vgcjax.data import ids
from vgcjax.interop.team import team_from_sets

TYPE_IDX = {t: i + 1 for i, t in enumerate(["Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting", "Poison",
                                            "Ground", "Flying", "Psychic", "Bug", "Rock", "Ghost", "Dragon", "Dark",
                                            "Steel", "Fairy"])} | {"???": 19}
QKIND = {"move": S.Q_MOVE, "switch": S.Q_SWITCH, "instaswitch": S.Q_INSTASWITCH, "runSwitch": S.Q_RUN_SWITCH,
         "megaEvo": S.Q_MEGA, "beforeTurn": S.Q_BEFORE_TURN, "beforeTurnMove": S.Q_BEFORE_TURN_MOVE,
         "priorityChargeMove": S.Q_PRIORITY_CHARGE, "revivalblessing": S.Q_REVIVAL, "residual": S.Q_RESIDUAL,
         "start": S.Q_START}
_I = {name: {x: i for i, x in enumerate(getattr(ids, name))} for name in ("SPECIES", "MOVES", "ABILITIES", "ITEMS",
                                                                           "CONDITIONS")}
BOOST7 = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
STAT5 = ["atk", "def", "spa", "spd", "spe"]
MR = {True: S.MR_TRUE, False: S.MR_FALSE, None: S.MR_NULL}


def _strip(ref: str | None) -> str | None:
    """'[Species:falinks]' -> 'falinks'."""
    if ref is None:
        return None
    if isinstance(ref, str) and ref.startswith("[") and ":" in ref:
        return ref[ref.index(":") + 1:-1]
    return ref


def _move_id(x) -> int:
    if not x:
        return 0
    if isinstance(x, dict):
        x = x.get("move") or x.get("id")
    return _I["MOVES"][_strip(x)]


class _Refs:
    """Resolve position-based Pokemon refs of one snapshot to engine refs (side*4 + b)."""

    def __init__(self, state: dict, ident):
        self.by_species = [{e["species"]: b for b, e in enumerate(ident[s])} for s in range(2)]
        self.pos_ref = {}
        for s, side in enumerate(state["sides"]):
            for pos, p in enumerate(side["pokemon"]):
                self.pos_ref[f"p{s + 1}{'abcdef'[pos]}"] = s * 4 + self.by_species[s][p["set"]["species"]]

    def __call__(self, ref) -> int:
        if not ref:
            return -1
        return self.pos_ref.get(_strip(ref), -1)


def from_ps_snapshot(snap: dict, team_sets) -> S.State:
    ps = snap["state"]
    ident = snap["ident"]
    ts = snap.get("turn_state") or {}
    refs = _Refs(ps, ident)
    team = team_from_sets(team_sets)
    st = S.empty_state(team)
    st = _np_tree(st)
    m = st.mons
    sides = st.sides
    for s, side in enumerate(ps["sides"]):
        sides.brought_sheet_idx[s] = [e["sheet"] for e in ident[s]]
        sides.ps_order[s] = [refs.by_species[s][p["set"]["species"]] for p in side["pokemon"]]
        for slot, a in enumerate(side["active"]):
            r = refs(a)
            sides.active[s, slot] = r % 4 if r >= 0 else -1
        sides.pokemon_left[s] = side["pokemonLeft"]
        sides.total_fainted[s] = side["totalFainted"]
        sides.fainted_this_turn[s] = bool(side.get("faintedThisTurn"))
        sides.fainted_last_turn[s] = bool(side.get("faintedLastTurn"))
        for p in side["pokemon"]:
            b = refs.by_species[s][p["set"]["species"]]
            _mon(m, s, b, p, ident[s][b]["sheet"])
            _attacked_by(m, s, b, p, refs)
            _effect_states(m, s, b, p, refs)
            if p.get("illusion"):                 # pokemon.illusion -> Events.alias (effects/batch_forme.py)
                st.events.alias[s * 4 + b] = refs(p["illusion"])
    meta = st.meta
    rs = ps.get("requestState", "")
    meta_vals = dict(
        phase=S.DONE if ps.get("ended") else {"move": S.MOVE, "switch": S.SWITCH, "teampreview": S.PREVIEW}.get(rs, S.MOVE),
        turn=ps["turn"], mid_turn=bool(ps.get("midTurn")), effect_seq=ps.get("effectOrder", 0),
        last_successful_move=_move_id(_strip(ps.get("lastSuccessfulMoveThisTurn"))),
    )
    for k, v in meta_vals.items():
        getattr(meta, k)[...] = v
    if ps.get("ended"):
        w = ps.get("winner") or ""
        meta.winner[...] = 0 if w == "p1" else 1 if w == "p2" else 2
    fq = [refs(f["target"]) for f in ps.get("faintQueue", [])]
    meta.faint_queue[:len(fq)] = fq
    meta.faint_queue_len[...] = len(fq)
    _queue(st, ps.get("queue", []), refs, ts.get("prepend", []))
    sc = st.scratch
    ords = ts.get("ords") or {}
    if ts.get("ordTurn") == ps["turn"]:
        sc.select_ord[...] = ords.get("select", 0)
        sc.runswitch_ord[...] = ords.get("runswitch", 0)
        sc.fieldevent_ord[...] = ords.get("fieldevent", 0)
        sc.eachevent_ord[...] = ords.get("eachevent", 0)
        sc.mulhook_ord[...] = ords.get("mulhook", 0)
        sc.insert_ord[...] = ords.get("insert", 0)
        for r, n in ts.get("moveActs", []):
            if r >= 0:
                sc.move_actions[r // 4, r % 4] = n
    _field(st, ps["field"], refs)
    for s, side in enumerate(ps["sides"]):
        _side_conditions(st, s, side.get("sideConditions") or {}, refs)
    import jax
    return jax.tree_util.tree_map(lambda x: np.asarray(x), st)


def _np_tree(st):
    import jax
    return jax.tree_util.tree_map(lambda x: np.array(x), st)


def _mon(m, s, b, p, sheet):
    w = lambda name, v: getattr(m, name).__setitem__((s, b), v)  # noqa: E731
    w("sheet_idx", sheet)
    w("species", _I["SPECIES"][_strip(p["species"])])
    w("base_species", _I["SPECIES"][_strip(p["baseSpecies"])])
    types = [TYPE_IDX[t] for t in p["types"]] + [-1, -1]
    m.types[s, b] = types[:2]
    w("added_type", TYPE_IDX.get(p.get("addedType") or "", 0))
    m.stats[s, b] = [p["storedStats"][k] for k in STAT5]
    w("hp", p["hp"])
    w("maxhp", p["maxhp"])
    w("ability", _I["ABILITIES"][p["ability"]])
    w("base_ability", _I["ABILITIES"][p["baseAbility"]])
    w("ability_seq", (p.get("abilityState") or {}).get("effectOrder", 0))
    w("ability_state_of", _I["ABILITIES"][(p.get("abilityState") or {}).get("id") or p["ability"]])
    w("item", _I["ITEMS"][p["item"]] if p["item"] else 0)
    w("item_seq", (p.get("itemState") or {}).get("effectOrder", 0))
    w("last_item", _I["ITEMS"][p["lastItem"]] if p.get("lastItem") else 0)
    nat = p["set"].get("nature") or "Serious"
    w("nature", ids.NATURES.index(nat.lower()))
    evs = p["set"].get("evs") or {}
    m.sp[s, b] = [evs.get(k, 0) for k in ["hp", "atk", "def", "spa", "spd", "spe"]]
    for j, ms in enumerate(p["moveSlots"][:4]):
        m.move_ids[s, b, j] = _I["MOVES"][ms["id"]]
        m.pp[s, b, j] = ms["pp"]
        m.maxpp[s, b, j] = ms["maxpp"]
        d = ms.get("disabled")
        m.move_disabled[s, b, j] = 2 if d == "hidden" else 1 if d else 0
        m.move_used[s, b, j] = bool(ms.get("used"))
    w("transformed", bool(p.get("transformed")))
    w("hero_msg", bool(p.get("heroMessageDisplayed")))   # Zero to Hero (effects/batch8c.py)
    if p.get("transformed"):                     # baseMoveSlots pp | disabled << 8 (state.py Mons.base_slots)
        for j, ms in enumerate((p.get("baseMoveSlots") or [])[:4]):
            m.base_slots[s, b, j] = int(ms["pp"]) | ((1 if ms.get("disabled") else 0) << 8)
    st_ = p.get("status") or ""
    w("status", _I["CONDITIONS"][st_] if st_ else 0)
    m.boosts[s, b] = [p["boosts"][k] for k in BOOST7]
    for k in ("fainted", "faintQueued", "isActive", "newlySwitched", "beingCalledBack", "isStarted", "forceSwitchFlag",
              "statsRaisedThisTurn", "statsLoweredThisTurn", "usedItemThisTurn"):
        name = {"faintQueued": "faint_queued", "isActive": "is_active", "newlySwitched": "newly_switched",
                "beingCalledBack": "being_called_back", "isStarted": "is_started", "forceSwitchFlag": "force_switch_flag",
                "statsRaisedThisTurn": "stats_raised_this_turn", "statsLoweredThisTurn": "stats_lowered_this_turn",
                "usedItemThisTurn": "used_item_this_turn"}.get(k, k)
        w(name, bool(p.get(k)))
    w("active_turns", p.get("activeTurns", 0))
    w("active_move_actions", p.get("activeMoveActions", 0))
    sf = p.get("switchFlag")
    w("switch_flag", 0 if not sf else 1 if sf is True else _I["MOVES"][sf] + 2)
    w("speed", p.get("speed", 0))
    w("last_move", _move_id(p.get("lastMove")))
    w("last_move_used", _move_id(p.get("lastMoveUsed")))
    from vgcjax.core.dex import load_tables_np                    # base type (the snapshot has no ModifyType info)
    w("last_move_used_type", int(load_tables_np()["move_type"][_move_id(p.get("lastMoveUsed"))]))
    w("last_move_target_loc", p.get("lastMoveTargetLoc") or 0)
    w("move_this_turn", _move_id(p.get("moveThisTurn")))
    w("move_this_turn_result", MR.get(p["moveThisTurnResult"], S.MR_UNDEF) if "moveThisTurnResult" in p else S.MR_UNDEF)
    w("move_last_turn_result", MR.get(p["moveLastTurnResult"], S.MR_UNDEF) if "moveLastTurnResult" in p else S.MR_UNDEF)
    h = p.get("hurtThisTurn")
    w("hurt_this_turn", -1 if h is None else h)
    w("last_damage", p.get("lastDamage", 0))
    w("times_attacked", p.get("timesAttacked", 0))
    tr = p.get("trapped")
    w("trapped", 2 if tr == "hidden" else 1 if tr else 0)
    w("can_mega", bool(p.get("canMegaEvo")))
    w("weight_hg", p["weighthg"])
    w("previously_switched_in", p.get("previouslySwitchedIn", 0))


def _field_value(kind, v, refs):
    if isinstance(v, bool) or isinstance(v, (int, float)):
        return int(v)
    if kind == "move":
        return _move_id(v)
    if kind == "cond":
        return _I["CONDITIONS"].get(_strip(v), 0)
    if kind == "mon":
        return refs(v)
    return 0


def _effect_states(m, s, b, p, refs):
    """pokemon.volatiles -> vol_bits / vol_dur / vol_fx (declared fields of the VOL_STATEFUL volatiles) and
    pokemon.statusState -> status_state (declared fields, presence bits | status << 8): the public volatiles observe
    shows (env/obs.py VOL_FIELDS) and the toxic stage. Field layout: effects/conditions.py."""
    from vgcjax.effects import registry  # noqa: F401  (declares every condition's fields)
    from vgcjax.effects import conditions as CO
    for name, eff in (p.get("volatiles") or {}).items():
        c = _I["CONDITIONS"].get(name, -1)
        if not (ids.VOL_BASE <= c < ids.VOL_END):
            continue
        k = c - ids.VOL_BASE
        m.vol_bits[s, b, k // 32] |= np.uint32(1 << (k % 32))
        m.vol_dur[s, b, k] = int(eff.get("duration") or 0)
        fi = int(S.VOL_FIDX[k])
        if fi >= 0:
            pres = 0
            for key, j, kind in CO.FIELDS.get(name, []):
                if key in eff and eff[key] is not None:
                    m.vol_fx[s, b, fi, j - 1] = _field_value(kind, eff[key], refs)
                    pres |= 1 << j
            m.vol_fx[s, b, fi, 3] = pres
    st_ = p.get("status") or ""
    ss = p.get("statusState") or {}
    if st_ and st_ in _I["CONDITIONS"]:
        pres = 0
        for key, j, kind in CO.FIELDS.get(st_, []):
            if key in ss and ss[key] is not None:
                m.status_state[s, b, j] = _field_value(kind, ss[key], refs)
                pres |= 1 << j
        m.status_state[s, b, 0] = int(ss.get("duration") or 0)
        m.status_state[s, b, 3] = pres | (_I["CONDITIONS"][st_] << 8)


def _attacked_by(m, s, b, p, refs):
    """pokemon.attackedBy -> Mons.dmg_by (effects/batch9a.py got_attacked): per source the latest entry with a numeric
    damageValue, in list order (seq 1, 2, ...); slot 'p2a' -> side*2+pos."""
    m.dmg_by[s, b] = 0
    for n, a in enumerate(p.get("attackedBy") or []):
        src = refs(a.get("source"))
        dv = a.get("damageValue")
        if src < 0 or isinstance(dv, bool) or not isinstance(dv, (int, float)):
            continue
        slot = str(a.get("slot") or "p1a")
        code = (int(slot[1]) - 1) * 2 + "abc".index(slot[2])
        m.dmg_by[s, b, src] = [n + 1, int(a.get("damage", 0)), code, 1 if a.get("thisTurn") else 0]


def _queue(st, queue, refs, prepend):
    q = st.queue
    for i, a in enumerate(queue[:S.QMAX]):
        kind = QKIND[a["choice"]]
        r = refs(a.get("pokemon"))
        side = r // 4 if r >= 0 else (0 if a.get("side") in (None, "[Side:p1]") else 1)
        frac = a.get("fractionalPriority", 0) or 0
        prio = a.get("priority", 0) or 0
        q.valid[i] = True
        q.prepend[i] = i in prepend
        q.kind[i] = kind
        q.order[i] = a.get("order", S.ORDER.get(kind, 200))
        q.frac10[i] = round(frac * 10)
        q.priority10[i] = round(prio * 10)
        q.speed[i] = a.get("speed", 0) or 0
        q.side[i] = side
        q.actor_b[i] = r % 4 if r >= 0 else -1
        q.move_slot[i] = a.get("moveSlot", -1) if a.get("moveSlot") is not None else -1
        mid = a.get("moveid") or (_strip(a["move"]["move"]) if isinstance(a.get("move"), dict) else None)
        q.move_id[i] = _I["MOVES"][mid] if mid else 0
        q.target_loc[i] = a.get("targetLoc", 0) or 0
        q.original_target[i] = refs(a.get("originalTarget"))
        q.mega[i] = bool(a.get("mega"))
        t = refs(a.get("target")) if a["choice"] in ("switch", "instaswitch") else -1
        q.switch_target_b[i] = t % 4 if t >= 0 else -1
        se = a.get("sourceEffect")
        q.source_effect[i] = _move_id(_strip(se)) if isinstance(se, str) and se.startswith("[Move:") else 0
        q.seq[i] = i
    st.scratch.queue_seq[...] = len(queue)


# durationCallback extenders (obs-only State.field.dur_ext / sides.side_cond_ext): PS data/conditions.ts sunnyday /
# raindance / sandstorm / snowscape and data/moves.ts reflect / lightscreen / auroraveil / the terrains: 8 turns when
# the source holds the item, else the base duration.
_EXTENDER = {"sunnyday": "heatrock", "raindance": "damprock", "sandstorm": "smoothrock", "snowscape": "icyrock",
             "reflect": "lightclay", "lightscreen": "lightclay", "auroraveil": "lightclay",
             "electricterrain": "terrainextender", "grassyterrain": "terrainextender",
             "psychicterrain": "terrainextender", "mistyterrain": "terrainextender"}
_EXTENDED = 8
_HAZARDS = ("stealthrock", "spikes", "toxicspikes", "stickyweb")     # effects/hazards.py: effectOrder in raw slot EO


def _ext(st, name, es, refs) -> int:
    """The extension a snapshot's condition was set with. PS keeps no record of it: the source's current item (it may
    have changed since: then only a duration above the base proves it)."""
    from vgcjax.core.dex import load_tables_np
    base = int(load_tables_np()["cond_duration"][_I["CONDITIONS"][name]])
    item = _EXTENDER.get(name)
    if item is None or item not in _I["ITEMS"]:
        return 0
    src = refs(es.get("source"))
    held = src >= 0 and int(st.mons.item[src // 4, src % 4]) == _I["ITEMS"][item]
    return _EXTENDED - base if held or (es.get("duration", 0) or 0) > base else 0


def _side_conditions(st, s, conds, refs):
    """side.sideConditions -> side_cond_bits / side_cond_state (duration, the declared fields with their presence bits:
    the inverse of harness/project.py _eff_state; hazards' effectOrder) / side_cond_ext."""
    from vgcjax.effects import conditions as CO
    from vgcjax.effects import registry  # noqa: F401  (field declarations)
    sd = st.sides
    bits = 0
    for name, es in conds.items():
        k = _I["CONDITIONS"][name] - ids.SIDE_BASE
        bits |= 1 << k
        row = np.zeros(4, np.int16)
        row[0] = es.get("duration", 0) or 0
        for key, slot, kind in CO.FIELDS.get(name, []):
            if key in es:
                assert kind == "int", (name, key, kind)
                row[slot] = es[key]
                row[3] |= 1 << slot
        if name in _HAZARDS:
            row[2] = es.get("effectOrder", 0)
        sd.side_cond_state[s, k] = row
        sd.side_cond_ext[s, k] = _ext(st, name, es, refs)
        sd.side_cond_src[s, k] = refs(es.get("source"))
    sd.side_cond_bits[s] = bits


def _field(st, field, refs):
    f = st.field
    for i, (key, arr, state) in enumerate((("weather", f.weather, f.weather_state),
                                           ("terrain", f.terrain, f.terrain_state))):
        v = field.get(key)
        if v:
            arr[...] = _I["CONDITIONS"][v]
            es = field.get(key + "State") or {}
            state[0] = es.get("duration", 0) or 0
            state[1] = es.get("effectOrder", 0)
            f.dur_ext[i] = _ext(st, v, es, refs)
            f.dur_src[i] = refs(es.get("source"))
    bits = 0
    for pw, es in (field.get("pseudoWeather") or {}).items():
        k = _I["CONDITIONS"][pw] - ids.PW_BASE
        bits |= 1 << k
        f.pw_state[k, 0] = es.get("duration", 0) or 0
        f.pw_state[k, 1] = es.get("effectOrder", 0)
    f.pw_bits[...] = bits
