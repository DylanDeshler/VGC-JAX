"""Replay materialisation for the viewer (design 13, Playback): a captured battle (train/replays.py npz) -> battle.json.
numpy only (no JAX); cached next to the npz as <id>.battle.json (rebuilt when the npz, this format or dex.json changes).

battle.json
  meta        index fields + source ('engine' / 'mock' / 'oracle'), players, learner_seat, finished, has_events,
              has_belief, opp_policy, keys
  teams[2]    per side (0 = p1): sheets[6] {sheet, species, name, types, item, ability, nature, gender, moves[4],
              sp[6], stats[5], maxhp}, brought[4] (sheet index of brought mon b), label ('learner' / opponent name)
  protocol    PS protocol lines (protocol_out: synthetic header, every step's records, |win| / |tie|)
  steps[T]    per env step t: turn (after the step), has_dec[2], actions[2] (labels of the decisions made), reward[2],
              done, hp[2] (HP-fraction sums after the step), remaining[2], err (flags), events (decoded records, each
              with `line`, its protocol index), lines [start, end) into protocol, overflow (records lost), board (index
              into boards of the state the step started from), value[2] (each seat's value estimate where introspected)
  boards[]    the state before each decision step, plus the end: {t, turn, phase, views: {truth, p0, p1}} (p<s>: seat
              s's observation; truth: both seats' own halves). A view: field {weather, weather_turns, terrain,
              terrain_turns, pseudo [{id, turns}]}, sides[2] {left, fainted, mega_used, conditions [{id, turns}],
              mons [{b, sheet, species, slot (0 / 1 / -1), hp_pct, hp, maxhp, status, fainted, boosts {stat: n},
              item, ability, item_known, ability_known, can_mega, volatiles [ids]}], unseen (opponent brought mons not
              yet seen)}
  decisions[] per introspected decision: t, seat, kind ('preview' / 'move'), value, value_delta (vs the seat's
              previous decision), entropy, entropy_norm, chosen {a, b, label}, slot_a [top 8 {a, label, p}], slot_b
              [top 8 given the chosen A], joint [top 5 {a, b, label, p}], preview [top 5 {order: [names], p}]
  beliefs[]   (Bo1) per decision board and seat: t, seat, slots[6] {sheet, species, top [3 {p, item, ability, nature,
              moves}], p_true, truth {item, ability, nature, moves}, sp_mean[6], sp_std[6], sp_true[6], flags}
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np

from vgcjax.data import ids
from vgcjax.env.obs import MEGA_ABILITY

TYPE_NAMES = {v: k[5:].title() for k, v in vars(ids).items() if k.startswith("TYPE_") and isinstance(v, int)}


def species_types(sp_id: int) -> list[str]:
    """The species' types (public: from the species / forme alone)."""
    from train import knowledge as KN
    t = KN._T["species_types"][int(sp_id)] if 0 < int(sp_id) < KN.N_SPECIES else []
    return [TYPE_NAMES.get(int(x), "") for x in t if int(x) > 0]


_KN_FN = None


def knowledge_of(o, belief, opp_player, player):
    """The policy's game-knowledge features (train/knowledge.py) at this decision, readable: for each own active
    slot and move, the expected damage (% of the target's current HP), P(KO) and P(moving first) against each foe
    slot; for each own brought mon, each foe active's best expected damage into it, P(KO) and P(foe faster)."""
    global _KN_FN
    import jax
    import jax.numpy as jnp
    from train import belief_obs as BO
    from train import knowledge as KN
    from vgcjax.env.obs import Obs
    if _KN_FN is None:
        _KN_FN = jax.jit(KN.knowledge)
    from vgcjax.env.obs import NVOL
    ob = Obs(**{k: jnp.asarray(o[k]) if k in o else jnp.zeros((2, 4, NVOL), jnp.int16)   # old replays: no vol
                for k in Obs.__dataclass_fields__})
    bl = None if belief is None else BO.BeliefObs(**{k: jnp.asarray(v) for k, v in belief.items()})
    kn = jax.device_get(_KN_FN(ob, bl))
    mon = o["mon"]
    sp = lambda k, b: _name(ids.SPECIES, mon[k][b][8])          # noqa: E731
    foes = {int(mon[1][b][2]): sp(1, b) for b in range(4) if mon[1][b][0] > 0 and mon[1][b][2] >= 0}
    pct = lambda x: round(float(x) * 100.0)                     # noqa: E731
    moves = []
    for k in range(2):
        sh = _active_sheet(o, k)
        if sh is None:
            continue
        mv = []
        for j in range(4):
            mid = int(o["sheet"][0][sh][5 + j])
            if mid <= 0:
                continue
            vs = [dict(target=foes[t], dmg=pct(kn.move[k, j, t, 0]), ko=_f(kn.move[k, j, t, 1], 2),
                       immune=bool(kn.move[k, j, t, 2] > 0.5), first=_f(kn.move[k, j, t, 3], 2),
                       ko2=_f(kn.move[k, j, t, 4], 2))
                  for t in range(2) if t in foes]
            if kn.move[k, j, 2, 0] > 0 or kn.move[k, j, 2, 3] > 0:      # damage into the own ally
                vs.append(dict(target="ally", dmg=pct(kn.move[k, j, 2, 0]), ko=_f(kn.move[k, j, 2, 1], 2),
                               immune=bool(kn.move[k, j, 2, 2] > 0.5), first=None, ko2=_f(kn.move[k, j, 2, 4], 2),
                               spread=bool(kn.move[k, j, 2, 3] > 0.5)))
            mv.append(dict(move=_name(ids.MOVES, mid), vs=vs))
        moves.append(dict(slot=k, mon=_name(ids.SPECIES, o["sheet"][0][sh][0]), moves=mv))
    threats = []
    for b in range(4):
        if mon[0][b][0] <= 0:
            continue
        fr = [dict(foe=foes[t], dmg=pct(kn.own[b, 3 * t]), ko=_f(kn.own[b, 3 * t + 1], 2),
                   faster=_f(kn.own[b, 3 * t + 2], 2), ko2=_f(kn.own[b, 12 + t], 2)) for t in range(2) if t in foes]
        threats.append(dict(mon=sp(0, b), active=bool(mon[0][b][2] >= 0), hp_pct=None, vs=fr,
                            ko_both=_f(kn.own[b, 14], 2)))
    return dict(moves=moves, threats=threats)

from train.dash import dex, protocol_out as PO

FORMAT_VERSION = 6   # 6: team-preview boards name the brought mons (were blank placeholder rows: no sprites for the leads); 5: switch positions from the next decision board; 4: continuation steps keep only their new records (the real env's span is the whole decision)
PREVIEW_ORDERS = np.array(list(itertools.permutations(range(6), 4)), np.int8)   # == vgcjax.env.actions.PREVIEW_ORDERS
NA = 29
BOOSTS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
END_REASONS = ("none", "ko", "turn_cap", "tie", "error")
# Obs mon row columns (vgcjax/env/obs.py MON_FIELDS)
M_PRESENT, M_SHEET, M_SLOT, M_HP, M_HPC, M_MAXHP, M_STATUS, M_FAINT, M_SPECIES, M_ITEM, M_ABILITY, M_LAST, M_ATURNS = \
    range(13)
M_BOOST0, M_CANMEGA, M_ACTIVE = 13, 20, 21


def _name(tab, i):
    i = int(i)
    return tab[i] if 0 < i < len(tab) else ""


def _cond(i):
    return _name(ids.CONDITIONS, i)


def _nature(i):
    i = int(i)
    return ids.NATURES[i] if 0 <= i < len(ids.NATURES) else ""


def _f(x, nd=4):
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


class Npz:
    """Grouped access to a replay npz: obs(prefix) -> {field: array}."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.a = {k: z[k] for k in z.files}
        self.meta = json.loads(str(self.a["meta"]))

    def group(self, prefix):
        n = len(prefix) + 1
        return {k[n:]: v for k, v in self.a.items() if k.startswith(prefix + "/")}

    def get(self, k, default=None):
        return self.a.get(k, default)


# ------------------------------------------------------------------------------------------------------------ teams
def team_of(obs_seat):
    """Truth team of a seat from its own obs (sheet[0] / own rows / mon[0] brought order)."""
    sheet = obs_seat["sheet"][0]
    own = obs_seat["own"]
    sheets = []
    for i in range(6):
        r = sheet[i]
        sp = _name(ids.SPECIES, r[0])
        sheets.append(dict(sheet=i, species=sp, name=dex.species(sp) if sp else "", types=dex.species_types(sp),
                           item=_name(ids.ITEMS, r[1]), ability=_name(ids.ABILITIES, r[2]), nature=_nature(r[3]),
                           gender=int(r[4]), moves=[_name(ids.MOVES, m) for m in r[5:9]],
                           stats=[int(x) for x in own[i, 0:5]], sp=[int(x) for x in own[i, 5:11]],
                           maxhp=int(own[i, 12])))
    return sheets


def brought_of(mon_own):
    """Sheet index of brought mon b from a seat's own mon rows [4, 22] (empty before team preview)."""
    return [int(r[M_SHEET]) for r in mon_own if r[M_PRESENT] > 0]


# ------------------------------------------------------------------------------------------------------------ boards
def _field(f):
    npw = (len(f) - 4) // 2
    pseudo = [dict(id=_cond(ids.PW_BASE + k), turns=int(f[4 + npw + k])) for k in range(npw) if f[4 + k]]
    return dict(weather=_cond(f[0]), weather_turns=int(f[1]), terrain=_cond(f[2]), terrain_turns=int(f[3]),
                pseudo=pseudo)


def _side_row(r):
    conds = [dict(id=_cond(ids.SIDE_BASE + k), turns=int(v)) for k, v in enumerate(r[3:]) if v]
    return dict(left=int(r[0]), fainted=int(r[1]), mega_used=bool(r[2]), conditions=conds)


def _mon(r, own: bool, b=None):
    boosts = {BOOSTS[k]: int(r[M_BOOST0 + k]) for k in range(7) if r[M_BOOST0 + k]}
    hp, maxhp = int(r[M_HP]), int(r[M_MAXHP])
    pct = (0 if hp <= 0 else max(1, (100 * hp) // max(maxhp, 1))) if own else hp
    return dict(b=b, sheet=int(r[M_SHEET]), species=_name(ids.SPECIES, r[M_SPECIES]), slot=int(r[M_SLOT]),
                hp_pct=pct, hp=hp if own else None, maxhp=maxhp if own else None, status=_cond(r[M_STATUS]),
                fainted=bool(r[M_FAINT]), boosts=boosts, item=_name(ids.ITEMS, r[M_ITEM]),
                ability=_name(ids.ABILITIES, r[M_ABILITY]), can_mega=bool(r[M_CANMEGA]),
                types=species_types(r[M_SPECIES]),
                last_move=_name(ids.MOVES, r[M_LAST]), active=bool(r[M_ACTIVE]) or int(r[M_SLOT]) >= 0)


def seat_view(o, seat: int, brought_abs):
    """Seat `seat`'s observation (single obs: fields without batch dims) as a board in absolute side order."""
    sides = [None, None]
    for k, s in ((0, seat), (1, 1 - seat)):
        row = _side_row(o["side"][k])
        mons = []
        for j in range(4):
            r = o["mon"][k][j]
            if r[M_PRESENT] <= 0:
                continue
            b = j if k == 0 else (brought_abs[s].index(int(r[M_SHEET])) if int(r[M_SHEET]) in brought_abs[s] else None)
            m = _mon(r, own=(k == 0), b=b)
            m["item_known"] = m["ability_known"] = True
            mons.append(m)
        row["mons"] = mons
        row["unseen"] = max(0, 4 - len(mons)) if k == 1 else 0
        sides[s] = row
    return dict(field=_field(o["field"]), sides=sides)


def truth_view(o_by_seat, brought_abs):
    """Both seats' own halves; item / ability _known = the other seat's obs shows them."""
    v0 = seat_view(o_by_seat[0], 0, brought_abs)
    v1 = seat_view(o_by_seat[1], 1, brought_abs)
    sides = [v0["sides"][0], v1["sides"][1]]
    for s, other in ((0, v1), (1, v0)):
        seen = {m["sheet"]: m for m in other["sides"][s]["mons"]}
        for m in sides[s]["mons"]:
            o = seen.get(m["sheet"])
            m["item_known"] = bool(o and (o["item"] == m["item"]) and m["item"] != "") or m["item"] == ""
            m["ability_known"] = bool(o and o["ability"] == m["ability"])
            m["seen"] = o is not None
    return dict(field=v0["field"], sides=sides)


def _slice(group, d, s=None):
    """{field: arr[d] (or arr[d, s])} of an obs group."""
    out = {}
    for k, v in group.items():
        if k.startswith("bel/"):
            continue
        out[k] = v[d] if s is None else v[d, s]
    return out


# ------------------------------------------------------------------------------------------------------------ actions
def _active_sheet(o, k):
    """Own sheet index in field slot k (or None)."""
    for r in o["mon"][0]:
        if r[M_PRESENT] > 0 and int(r[M_SLOT]) == k:
            return int(r[M_SHEET])
    return None


def _foe_name(o, t):
    for r in o["mon"][1]:
        if r[M_PRESENT] > 0 and int(r[M_SLOT]) == t:
            return dex.species(_name(ids.SPECIES, r[M_SPECIES]))
    return None


def slot_label(o, slot_k: int, a: int, opp_player: str, own_player: str) -> str:
    """Readable slot action: 'Mega + Close Combat -> p2a Kingambit', 'Earthquake -> all', 'Switch -> X', 'Pass'."""
    a = int(a)
    if a == 28:
        return "Pass"
    if 24 <= a < 28:
        r = o["mon"][0][a - 24]
        sp = _name(ids.SPECIES, r[M_SPECIES]) if r[M_PRESENT] > 0 else ""
        return f"Switch -> {dex.species(sp) if sp else '#' + str(a - 24)}"
    m, t, mega = a // 6, (a % 6) // 2, a % 2
    sh = _active_sheet(o, slot_k)
    mid = _name(ids.MOVES, o["sheet"][0][sh][5 + m]) if sh is not None else ""
    info = dex.move_info(mid) if mid else dict(name=f"move {m + 1}", target="")
    tt = info["target"]
    if tt in ("allAdjacentFoes",):
        tgt = "both foes"
    elif tt in ("allAdjacent",):
        tgt = "all adjacent"
    elif tt in ("self", "allySide", "foeSide", "all", "allyTeam", "allies"):
        tgt = {"self": "self", "allySide": "own side", "foeSide": "foe side", "all": "field", "allyTeam": "team",
               "allies": "allies"}[tt]
    elif t == 2:
        tgt = f"ally ({own_player}{'ba'[slot_k]})"
    else:
        nm = _foe_name(o, t)
        tgt = f"{opp_player}{'ab'[t]}" + (f" {nm}" if nm else "")
    return f"{'Mega + ' if mega else ''}{info['name']} -> {tgt}"


def preview_label(o, idx: int) -> list:
    order = PREVIEW_ORDERS[int(idx)]
    sh = o["sheet"][0]
    return [dex.species(_name(ids.SPECIES, sh[i][0])) for i in order]


def _p(lp):
    return _f(np.exp(lp), 4) if lp > -1e8 else 0.0


def decision_of(intro, d, o, seat, player, opp_player, action):
    """One introspected decision (intro: {key: [D, ...]} arrays)."""
    is_prev = bool(intro["is_preview"][d])
    ln = float(intro["log_n"][d])
    ent = float(intro["entropy"][d])
    kind = "preview" if is_prev else "move"
    ms = o.get("masks_slot") if hasattr(o, "get") else None
    if not is_prev and ms is not None and not np.asarray(ms)[..., :24].any():
        kind = "switch"                                # a switch request (faint / U-turn replacement): no move legal
    out = dict(seat=seat, kind=kind, value=_f(intro["value"][d]), entropy=_f(ent),
               entropy_norm=_f(ent / ln) if ln > 1e-6 else None)
    if is_prev:
        out["preview"] = [dict(order=preview_label(o, i), p=_p(lp))
                          for i, lp in zip(intro["preview_top"][d], intro["preview_top_logp"][d])]
        out["chosen"] = dict(order=preview_label(o, action), label=" / ".join(preview_label(o, action)))
        return out
    a, b = int(action) // NA, int(action) % NA
    la, lb = intro["logp_a"][d], intro["logp_b"][d]
    lab = lambda k, x: slot_label(o, k, x, opp_player, player)  # noqa: E731
    top = lambda lp, k: [dict(a=int(i), label=lab(k, i), p=_p(lp[i])) for i in np.argsort(-lp, kind="stable")[:8]
                         if lp[i] > -1e8]  # noqa: E731
    out["chosen"] = dict(a=a, b=b, label=f"{lab(0, a)}  +  {lab(1, b)}")
    out["slot_a"] = top(la, 0)
    out["slot_b"] = top(lb, 1)
    out["joint"] = [dict(a=int(x), b=int(y), label=f"{lab(0, x)}  +  {lab(1, y)}", p=_p(lp))
                    for x, y, lp in zip(intro["joint_a"][d], intro["joint_b"][d], intro["joint_logp"][d])]
    return out


# ------------------------------------------------------------------------------------------------------------ belief
def belief_of(bel, d, s, truth_team, k_top=3):
    """Seat s's belief about the other side's sheets at decision d (bel: {field: [D, 2, ...]})."""
    p = bel["p"][d, s]
    slots = []
    for i in range(p.shape[0]):
        tr = truth_team[i]
        tmoves = sorted(m for m in tr["moves"] if m)
        order = np.argsort(-p[i], kind="stable")
        sk = []
        p_true = 0.0
        for k in range(p.shape[1]):
            mv = sorted(_name(ids.MOVES, m) for m in bel["moves"][d, s, i, k] if m > 0)
            it, ab, na = _name(ids.ITEMS, bel["item"][d, s, i, k]), _name(ids.ABILITIES, bel["ability"][d, s, i, k]), \
                _nature(bel["nature"][d, s, i, k])
            match = it == tr["item"] and ab == tr["ability"] and na == tr["nature"] and mv == tmoves
            if match:
                p_true += float(p[i, k])
            if k in order[:k_top] and p[i, k] > 0:
                sk.append(dict(p=_f(p[i, k]), item=it, ability=ab, nature=na, moves=mv, match=match, k=int(k)))
        sk.sort(key=lambda x: -x["p"])
        marg = {}
        for f, names, conv in (("item", ids.ITEMS, None), ("ability", ids.ABILITIES, None), ("nature", None, _nature)):
            acc = {}
            for k in range(p.shape[1]):
                v = bel[f][d, s, i, k]
                nm = conv(v) if conv else _name(names, v)
                acc[nm] = acc.get(nm, 0.0) + float(p[i, k])
            marg[f] = [dict(v=n, p=_f(q, 3)) for n, q in sorted(acc.items(), key=lambda x: -x[1])[:3] if q > 0.005]
        acc = {}
        for k in range(p.shape[1]):
            for m in set(int(x) for x in bel["moves"][d, s, i, k] if x > 0):
                acc[_name(ids.MOVES, m)] = acc.get(_name(ids.MOVES, m), 0.0) + float(p[i, k])
        marg["moves"] = [dict(v=n, p=_f(q, 3)) for n, q in sorted(acc.items(), key=lambda x: -x[1])[:6] if q > 0.005]
        slots.append(dict(sheet=i, species=tr["species"], top=sk, p_true=_f(p_true), marg=marg,
                          types=species_types(ids.SPECIES.index(tr["species"])) if tr["species"] in ids.SPECIES
                          else [],
                          truth=dict(item=tr["item"], ability=tr["ability"], nature=tr["nature"], moves=tmoves),
                          sp_mean=[_f(x * 32, 2) for x in bel["sp_mean"][d, s, i]],
                          sp_std=[_f(x * 16, 2) for x in bel["sp_std"][d, s, i]], sp_true=tr["sp"],
                          flags=[_f(x, 2) for x in bel["flags"][d, s, i]]))
    return slots


# ------------------------------------------------------------------------------------------------------------ main
def materialise(path: str) -> dict:
    z = Npz(path)
    meta = dict(z.meta)
    seat = int(meta["learner_seat"])
    obs = z.group("obs")
    bel = z.group("obs/bel")
    fin = z.group("fin_obs")
    dec = z.a["dec_step"].astype(int)
    T = len(z.a["turn"])
    labels = ["", ""]
    labels[seat], labels[1 - seat] = "learner", str(meta.get("opponent", "opponent"))
    players = ["p1", "p2"]
    seat_obs = [_slice(obs, 0, s) for s in range(2)]
    teams = [team_of(seat_obs[s]) for s in range(2)]
    brought = [[], []]
    for s in range(2):
        for d in range(len(dec)):
            if obs["meta"][d, s, 0] != 0:
                brought[s] = brought_of(obs["mon"][d, s, 0])
                break
        if not brought[s] and fin:
            brought[s] = brought_of(fin["mon"][s, 0])
    names = [[teams[s][i]["name"] for i in brought[s]] + [""] * (4 - len(brought[s])) for s in range(2)]
    species = [[teams[s][i]["species"] for i in brought[s]] + [""] * (4 - len(brought[s])) for s in range(2)]
    w = PO.Writer(names, species, players=labels)
    protocol = PO.battle_header(labels, [[t["species"] for t in teams[s]] for s in range(2)])

    # boards (before each decision step, plus the end)
    boards = []
    board_at = {}
    for j, t in enumerate(dec):
        o = [_slice(obs, j, s) for s in range(2)]
        views = dict(truth=truth_view(o, brought), p0=seat_view(o[0], 0, brought), p1=seat_view(o[1], 1, brought))
        boards.append(dict(t=int(t), turn=int(o[0]["meta"][1]), phase=int(o[0]["meta"][0]), views=views))
        board_at[int(t)] = j
    if fin:
        o = [{k: v[s] for k, v in fin.items() if not k.startswith("bel/")} for s in range(2)]
        views = dict(truth=truth_view(o, brought), p0=seat_view(o[0], 0, brought), p1=seat_view(o[1], 1, brought))
        boards.append(dict(t=T, turn=int(o[0]["meta"][1]), phase=int(o[0]["meta"][0]), views=views))

    _fill_preview(boards, teams, brought)

    # decisions
    intro = {who: z.group(who) for who in ("intro_l", "intro_o")}
    decisions = []
    dec_of = {}
    last_v = {}
    action = z.a["action"]
    for j, t in enumerate(dec):
        for who, s in (("intro_l", seat), ("intro_o", 1 - seat)):
            it = intro[who]
            if not it or not z.a["has_dec"][t, s]:
                continue
            o = _slice(obs, j, s)
            dd = decision_of(it, j, o, s, players[s], players[1 - s], action[t, s])
            if dd["kind"] == "move":
                try:
                    bj = {k[4:]: v[j, s] for k, v in obs.items() if k.startswith("bel/")} or None
                    dd["knowledge"] = knowledge_of(o, bj, players[1 - s], players[s])
                except Exception as e:                  # a feature view must never break the replay
                    dd["knowledge_error"] = repr(e)[:200]
            dd["t"] = int(t)
            v = dd["value"]
            dd["value_delta"] = _f(v - last_v[s]) if v is not None and s in last_v else None
            if v is not None:
                last_v[s] = v
            dec_of[(int(t), s)] = len(decisions)
            decisions.append(dd)

    # beliefs
    beliefs = []
    if bel:
        for j, t in enumerate(dec):
            for s in range(2):
                beliefs.append(dict(t=int(t), seat=s, board=j, slots=belief_of(bel, j, s, teams[1 - s])))

    # steps: records -> protocol lines; volatiles folded from the records into the boards
    has_ev = "ev_rec" in z.a
    vols = {r: set() for r in range(8)}
    single = {r: set() for r in range(8)}
    steps = []
    cur_board = 0
    def board_active(j):
        v = boards[j]["views"]["truth"]
        out = []
        for s in range(2):
            act = [None, None]
            for m in v["sides"][s]["mons"]:
                if m["slot"] in (0, 1) and m["b"] is not None:
                    act[m["slot"]] = s * 4 + m["b"]
            out.append(act)
        return out

    board_ts = sorted(board_at)
    for t in range(T):
        if t in board_at:
            cur_board = board_at[t]
            _apply_volatiles(boards[cur_board], vols, single, brought)
            for s, act in enumerate(board_active(cur_board)):
                if any(x is not None for x in act):
                    w.tr.set_active(s, act)
        nxt = next((u for u in board_ts if u > t), None)       # the decision board this step leads to
        w.tr.hint = board_active(board_at[nxt]) if nxt is not None else [None, None]
        recs, overflow = (PO.decode_step(z.a["ev_rec"][t], z.a["ev_n"][t]) if has_ev else ([], False))
        if has_ev and t > 0 and not z.a["done"][t - 1]:
            # A continuation call: the real env's records span the whole decision (vgcjax battle/step.py keeps
            # events.step_start across CONT calls, which the belief update needs), so the step repeats the previous
            # step's records as a prefix. Detected exactly (prefix equality; has_dec is also False on one-option
            # turns, which start a new span), then only the records this call wrote are kept.
            n0, n1 = int(z.a["ev_n"][t - 1]), int(z.a["ev_n"][t])
            if 0 < n0 <= n1 <= PO_NE and np.array_equal(z.a["ev_rec"][t][:n0], z.a["ev_rec"][t - 1][:n0]):
                recs = recs[n0:]
        start = len(protocol)
        turn_before = steps[-1]["turn"] if steps else 0
        for r in recs:
            ln = w.line(r)
            r["line"] = len(protocol) if ln is not None else None
            if ln is not None:
                protocol.append(ln)
            _fold(r, vols, single)
        w.end_step()
        turn = int(z.a["turn"][t])
        if turn > turn_before and not any(r["kind"] == "TURN" for r in recs) and not z.a["done"][t]:
            protocol.append(f"|turn|{turn}")                    # envs without TURN records (mock)
        hd = [bool(x) for x in z.a["has_dec"][t]]
        acts = [None, None]
        vals = [None, None]
        for s in range(2):
            i = dec_of.get((t, s))
            if i is not None:
                acts[s] = decisions[i]["chosen"]["label"]
                vals[s] = decisions[i]["value"]
        if bool(z.a["done"][t]):
            r = z.a["reward"][t]
            win = 0 if r[0] > r[1] else 1 if r[1] > r[0] else None
            protocol += PO.battle_end(win, labels)
        for r in recs:                                         # a Mega forme's single ability is public (setAbility)
            if r["kind"] == "DETAILSCHANGE" and r["v1"] in ids.SPECIES:
                mab = int(MEGA_ABILITY[ids.SPECIES.index(r["v1"])])
                if mab > 0:
                    r["ability"] = ids.ABILITIES[mab]
        steps.append(dict(t=t, turn=turn, has_dec=hd, actions=acts, value=vals,
                          reward=[_f(x) for x in z.a["reward"][t]], done=bool(z.a["done"][t]),
                          hp=[_f(x, 3) for x in z.a["hp_frac"][t]], remaining=[int(x) for x in z.a["remaining"][t]],
                          err=int(z.a["err"][t]), events=recs, lines=[start, len(protocol)],
                          overflow=int(max(0, int(z.a["ev_n"][t]) - PO_NE)) if has_ev and overflow else 0,
                          board=cur_board))
    if fin:
        _apply_volatiles(boards[-1], vols, single, brought)

    done = bool(z.a["done"][-1])
    r = z.a["reward"][-1, seat]
    end = int(z.a["end_reason"][-1]) if done else 0
    errs = int(np.bitwise_or.reduce(z.a["err"].astype(np.uint64))) if T else 0
    from vgcjax.battle import errors
    meta.update(source="mock" if not bel and not has_ev else meta.get("source", "engine"), players=labels,
                learner_seat=seat, outcome=("win" if r > 0 else "loss" if r < 0 else "draw") if done else "unfinished",
                turns=int(z.a["turn"][-1]), end_reason=END_REASONS[end] if 0 <= end < len(END_REASONS) else str(end),
                err_flags=errs, errors=errors.describe(errs), has_events=has_ev, has_belief=bool(bel),
                events_overflow=int(sum(1 for s in steps if s["overflow"])), steps=T,
                format_version=FORMAT_VERSION)
    return dict(meta=meta, teams=[dict(sheets=teams[s], brought=brought[s], label=labels[s], player=players[s])
                                  for s in range(2)],
                protocol=protocol, steps=steps, boards=boards, decisions=decisions, beliefs=beliefs)


PO_NE = 64


def _fill_preview(boards, teams, brought):
    """Team-preview boards: a seat's own mon rows are placeholders (no species / sheet, 0 HP) until the preview choice
    commits. The viewer replays the lead switch-ins on top of this board, so name each row from the brought order
    (known from the first decision board) at full HP; the opponent's rows stay unseen."""
    for bd in boards:
        if bd["phase"] != 0:
            continue
        for vk, view in bd["views"].items():
            for s, sd in enumerate(view["sides"]):
                for m in sd["mons"]:
                    if m["species"] or m["b"] is None or m["b"] >= len(brought[s]):
                        continue
                    sh = teams[s][brought[s][m["b"]]]
                    m.update(sheet=sh["sheet"], species=sh["species"], hp_pct=100, fainted=False)
                    if m["maxhp"] is not None:
                        m.update(hp=sh["maxhp"], maxhp=sh["maxhp"])
                    if not m["item"]:
                        m["item"] = sh["item"]
                    if not m["ability"]:
                        m["ability"] = sh["ability"]
                    if vk == "truth":                      # nothing is revealed to the other seat at preview
                        m.update(item_known=not m["item"], ability_known=False)


def _fold(r, vols, single):
    k, a = r["kind"], r["actor"]
    if a is None or not (0 <= a < 8) or k in ("SIDESTART", "SIDEEND"):
        if k == "TURN":
            for x in single.values():
                x.clear()
        return
    if k == "START" and r["move"]:
        vols[a].add(r["move"] if not r["move"].startswith("perish") else "perishsong")
    elif k == "END" and r["move"]:
        vols[a].discard(r["move"])
        if r["move"].startswith("perish"):
            vols[a].discard("perishsong")
    elif k == "SINGLETURN" and r["move"]:
        single[a].add(r["move"])
    elif k == "FAINT":
        vols[a].clear()


def _apply_volatiles(board, vols, single, brought):
    """Write the folded volatiles into every view's mons; mons off the field lose theirs (PS clears on switch-out)."""
    truth = board["views"]["truth"]
    for s in range(2):
        for m in truth["sides"][s]["mons"]:
            if m["b"] is None:
                continue
            ref = s * 4 + m["b"]
            if m["slot"] < 0:
                vols[ref].clear()
                single[ref].clear()
    for view in board["views"].values():
        for s in range(2):
            for m in view["sides"][s]["mons"]:
                ref = s * 4 + m["b"] if m["b"] is not None else None
                m["volatiles"] = sorted(vols[ref] | single[ref]) if ref is not None and m["slot"] >= 0 else []


# ------------------------------------------------------------------------------------------------------------ cache
def cached(npz_path: str) -> dict:
    """battle.json next to the npz, rebuilt when stale (npz / format / dex.json changed)."""
    out = npz_path[:-4] + ".battle.json"
    key = [os.path.getmtime(npz_path), FORMAT_VERSION, dex.version()]
    try:
        with open(out) as f:
            b = json.load(f)
        if b.get("_cache") == key:
            return b
    except (OSError, ValueError):
        pass
    b = materialise(npz_path)
    b["_cache"] = key
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(b, f, separators=(",", ":"), allow_nan=False)
    os.replace(tmp, out)
    return b


# ------------------------------------------------------------------------------------------------------------ index
def _num(q, k, cast=float):
    try:
        return cast(q[k]) if q.get(k) not in (None, "") else None
    except ValueError:
        return None


def query(rows: list, q: dict) -> list:
    """Filter index rows by the /api/replays query: update_min / update_max, opponent, outcome, turns_min / turns_max,
    end_reason, errors=1 (error flags other than the turn cap, or events overflow), species (substring of any team
    member, either side), swing_min (max |value swing| >= x)."""
    um, uM = _num(q, "update_min", int), _num(q, "update_max", int)
    tm, tM = _num(q, "turns_min", int), _num(q, "turns_max", int)
    sw = _num(q, "swing_min")
    opp, outc, endr = q.get("opponent") or "", q.get("outcome") or "", q.get("end_reason") or ""
    sp = (q.get("species") or "").lower().replace(" ", "").replace("-", "")
    errs = q.get("errors") in ("1", "true", "on")
    out = []
    for r in rows:
        if um is not None and r["update"] < um or uM is not None and r["update"] > uM:
            continue
        if tm is not None and r["turns"] < tm or tM is not None and r["turns"] > tM:
            continue
        if opp and r["opponent"] != opp or outc and r["outcome"] != outc or endr and r["end_reason"] != endr:
            continue
        if errs and not (r.get("errors") or r.get("events_overflow")):
            continue
        if sw is not None and not (r.get("max_value_swing") is not None and r["max_value_swing"] >= sw):
            continue
        if sp and not any(sp in m for m in (r.get("team_l") or []) + (r.get("team_o") or [])):
            continue
        out.append(r)
    return out


def facets(rows: list) -> dict:
    return dict(updates=sorted({r["update"] for r in rows}), opponents=sorted({r["opponent"] for r in rows}),
                end_reasons=sorted({r["end_reason"] for r in rows}), outcomes=sorted({r["outcome"] for r in rows}),
                turns=[min((r["turns"] for r in rows), default=0), max((r["turns"] for r in rows), default=0)])


def belief_calibration(run_dir: str, rows: list, max_battles: int = 200) -> dict:
    """Bo1 belief quality over the captured battles: the posterior of the true skeleton (sum of p over skeletons
    matching the opponent's real item / ability / nature / moves) per opponent sheet slot, by turn, from the learner's
    belief; plus calibration of the top skeleton (predicted max p vs how often it is the true one), 10 bins."""
    by_turn: dict = {}
    bins = np.zeros((10, 2))                                   # [sum correct, count] per max-p bin
    conf = np.zeros(10)
    n_b = 0
    for r in rows[-max_battles:]:
        path = os.path.join(run_dir, "replays", r["file"])
        try:
            z = Npz(path)
        except (OSError, ValueError, KeyError):
            continue
        bel = z.group("obs/bel")
        if not bel:
            continue
        seat = int(z.meta["learner_seat"])
        obs = z.group("obs")
        truth = team_of(_slice(obs, 0, 1 - seat))
        n_b += 1
        for d in range(len(z.a["dec_step"])):
            turn = int(obs["meta"][d, seat, 1])
            for i, sl in enumerate(belief_of(bel, d, seat, truth, k_top=1)):
                if not sl["species"]:
                    continue
                by_turn.setdefault(turn, []).append(sl["p_true"] or 0.0)
                if sl["top"]:
                    pm = sl["top"][0]["p"] or 0.0
                    k = min(int(pm * 10), 9)
                    bins[k] += (float(sl["top"][0]["match"]), 1.0)
                    conf[k] += pm
    turns = sorted(by_turn)
    return dict(battles=n_b, turns=turns, p_true_mean=[float(np.mean(by_turn[t])) for t in turns],
                p_true_q25=[float(np.quantile(by_turn[t], 0.25)) for t in turns],
                p_true_q75=[float(np.quantile(by_turn[t], 0.75)) for t in turns],
                n=[len(by_turn[t]) for t in turns],
                calib=[dict(bin=k, conf=float(conf[k] / bins[k, 1]) if bins[k, 1] else None,
                            acc=float(bins[k, 0] / bins[k, 1]) if bins[k, 1] else None, n=int(bins[k, 1]))
                       for k in range(10)])
