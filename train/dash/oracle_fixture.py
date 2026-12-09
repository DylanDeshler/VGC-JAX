"""A viewer fixture from oracle traces (no engine, no JAX): realistic battles for the replay viewer on a laptop, where the
real engine cannot be compiled. Reads `oracle.js gen --events` shards (PS protocol reduced to PublicEvents + PS's own
state projection at every decision) and writes a run directory the dashboard serves:

  <out>/train_log.jsonl, config.json      a two-line stub log (the run list needs one)
  <out>/replays/index.jsonl               rows like train/replays.py's
  <out>/replays/u0/<id>.battle.json       battle.json (train/dash/replay.py format) built directly: boards from the PS
                                          projections (truth; each seat's view hides the opponent's unseen mons and
                                          unrevealed items / abilities and shows HP as a percentage), events and
                                          protocol lines from the trace (protocol_out), one step per decision

Policy introspection does not exist in a trace: decisions carry the PS choice that was made and a *synthetic*,
clearly labelled distribution (meta.synthetic_policy) so the Decision tab can be exercised; values are a synthetic
tanh of the HP-sum difference. Beliefs are absent (the mock-env replays exercise the Belief tab).

$ node oracle/bin/oracle.js gen --n 20 --seed 31 --events --out /tmp/p3_traces/a      # in a checkout with a PS build
$ uv run python train/dash/oracle_fixture.py /tmp/p3_traces/a --out /tmp/dash_runs/oracle_fixture --n 12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from train.dash import dex, protocol_out as PO, replay as R  # noqa: E402

BOOSTS = R.BOOSTS


def _names(packed):
    return [(m.split("|")[0] or m.split("|")[1]) for m in packed.split("]")]


def _mon(p, own, known_item, known_ability):
    pct = 0 if p["hp"] <= 0 else max(1, 100 * p["hp"] // max(p["maxhp"], 1))
    slot = -1 if not p["slot"] else "ab".index(p["slot"][-1])
    return dict(b=p["b"] if p["b"] >= 0 else None, sheet=int(p["id"].split(":")[1]), species=p["species"], slot=slot,
                hp_pct=pct, hp=p["hp"] if own else None, maxhp=p["maxhp"] if own else None, status=p["status"],
                fainted=p["fainted"], boosts={k: v for k, v in p["boosts"].items() if v},
                item=p["item"] if own or known_item else "", ability=p["ability"] if own or known_ability else "",
                item_known=known_item, ability_known=known_ability, can_mega=p["canMegaEvo"], active=slot >= 0,
                last_move=p["lastMove"] or "", volatiles=sorted(p["volatiles"]), seen=p["ext"]["previouslySwitchedIn"] > 0)


def _view(proj, seat, revealed):
    """seat None = truth."""
    f = proj["field"]
    field = dict(weather=f["weather"], weather_turns=(f["weatherState"] or {}).get("duration", 0),
                 terrain=f["terrain"], terrain_turns=(f["terrainState"] or {}).get("duration", 0),
                 pseudo=[dict(id=k, turns=(v or {}).get("duration", 0)) for k, v in f["pseudoWeather"].items()])
    sides = []
    for s, side in enumerate(proj["sides"]):
        own = seat is None or seat == s
        mons = []
        for p in side["pokemon"]:
            if p["b"] < 0:
                continue
            seen = p["ext"]["previouslySwitchedIn"] > 0 or bool(p["slot"])
            if not own and not seen:
                continue
            ki, ka = (p["b"] + s * 4) in revealed["item"], (p["b"] + s * 4) in revealed["ability"]
            m = _mon(p, own, ki or (own and seat is not None), ka or (own and seat is not None))
            if seat is None:
                m["item_known"], m["ability_known"] = ki, ka
                m["item"], m["ability"] = p["item"], p["ability"]
            mons.append(m)
        conds = [dict(id=k, turns=(v or {}).get("duration", 0) or (v or {}).get("layers", 0))
                 for k, v in side["sideConditions"].items()]
        sides.append(dict(left=side["pokemonLeft"], fainted=side["ext"]["totalFainted"],
                          mega_used=any(not p["canMegaEvo"] and "mega" in p["species"] for p in side["pokemon"]),
                          conditions=conds, mons=mons, unseen=0 if own else max(0, 4 - len(mons))))
    return dict(field=field, sides=sides)


def _reveal(revealed, recs):
    for r in recs:
        a, k = r["actor"], r["kind"]
        if k in ("ITEM", "ENDITEM", "MEGA") and a is not None and a >= 0:
            revealed["item"].add(a)
        if k == "ABILITY" and a is not None and a >= 0:
            revealed["ability"].add(a)
        if k == "WEATHER" and r["flags"] & PO.F_FROM_ABILITY and r["actor"] >= 0:
            revealed["ability"].add(r["actor"])
        if k in ("DAMAGE", "HEAL") and r["flags"] == PO.F_FROM and dex.effect_kind(r["move"]) == "item":
            revealed["item"].add(a)


def _choice_label(choice, proj, side, sets):
    """PS choice text -> viewer label ('Mega + Close Combat -> p2a', 'Switch -> X', 'Pass')."""
    if not choice:
        return None
    if choice.startswith("team"):
        order = [int(c) - 1 for c in choice.split()[1]]
        return " / ".join(dex.species(sets[side][i]["species"]) for i in order if i < len(sets[side]))
    act = {p["slot"]: p for p in proj["sides"][side]["pokemon"] if p["slot"]}
    party = proj["sides"][side]["pokemon"]
    out = []
    for k, part in enumerate(choice.split(",")):
        w = part.split()
        if not w:
            continue
        if w[0] == "pass":
            out.append("Pass")
        elif w[0] == "switch":
            i = int(w[1]) - 1
            out.append(f"Switch -> {dex.species(party[i]['species']) if i < len(party) else w[1]}")
        elif w[0] == "move":
            mon = act.get(f"p{side + 1}{'ab'[k]}")
            mi = int(w[1]) - 1
            mv = mon["moves"][mi]["id"] if mon and mi < len(mon["moves"]) else w[1]
            tgt = ""
            nums = [x for x in w[2:] if x.lstrip("-").isdigit()]
            if nums:
                n = int(nums[0])
                tgt = f" -> p{2 - side}{'ab'[n - 1]}" if n > 0 else f" -> ally p{side + 1}{'ab'[-n - 1]}"
            else:
                tt = dex.move_info(mv)["target"]
                tgt = {"allAdjacentFoes": " -> both foes", "allAdjacent": " -> all adjacent", "self": " -> self"}.get(
                    tt, "")
            out.append(f"{'Mega + ' if 'mega' in w else ''}{dex.move(mv)}{tgt}")
    return "  +  ".join(out)


def _synthetic_policy(label, kind, seed):
    """A labelled stand-in distribution with the chosen action on top-ish (fixture only)."""
    h = int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16)
    p_chosen = 0.35 + (h % 50) / 100
    rest = [("(synthetic alternative %d)" % i, (1 - p_chosen) * w) for i, w in enumerate((0.5, 0.25, 0.15, 0.1))]
    top = sorted([(label, p_chosen)] + rest, key=lambda x: -x[1])
    ent = -sum(p * math.log(p) for _, p in top if p > 0)
    d = dict(kind=kind, entropy=round(ent, 4), entropy_norm=round(ent / math.log(len(top) + 3), 4))
    if kind == "preview":
        d["preview"] = [dict(order=lbl.split(" / ") if " / " in lbl else [lbl], p=round(p, 4)) for lbl, p in top]
    else:
        d["slot_a"] = [dict(a=i, label=lbl.split("  +  ")[0], p=round(p, 4)) for i, (lbl, p) in enumerate(top)]
        d["slot_b"] = [dict(a=i, label=lbl.split("  +  ")[-1], p=round(p, 4)) for i, (lbl, p) in enumerate(top)]
        d["joint"] = [dict(a=i, b=i, label=lbl, p=round(p, 4)) for i, (lbl, p) in enumerate(top)]
    return d


def battle_from_trace(recs, bid):
    h = recs[0]
    sets = h["team_sets"]
    names = [_names(t) for t in h["teams"]]
    decs = [r for r in recs[1:] if r.get("type") == "decision"]
    final = recs[-1] if recs[-1].get("type") == "final" else None
    brought = [[-1] * 4, [-1] * 4]
    for r in decs + ([final] if final else []):
        for s, side in enumerate(r["projection"]["sides"]):
            for p in side["pokemon"]:
                if 0 <= p["b"] < 4:
                    brought[s][p["b"]] = int(p["id"].split(":")[1])
    bnames = [[names[s][i] if i >= 0 else "" for i in brought[s]] for s in range(2)]
    bspecies = [[sets[s][i]["species"] if i >= 0 else "" for i in brought[s]] for s in range(2)]
    labels = ["learner (p1, random policy)", "opponent (p2, random policy)"]
    w = PO.Writer(bnames, bspecies, players=["p1", "p2"])
    protocol = PO.battle_header(["p1", "p2"], [[x["species"] for x in sets[s]] for s in range(2)])
    teams = []
    for s in range(2):
        sheets = []
        for i, x in enumerate(sets[s]):
            sheets.append(dict(sheet=i, species=x["species"], name=names[s][i], types=dex.species_types(x["species"]),
                               item=x["item"], ability=x["ability"], nature=x["nature"], gender=0, moves=x["moves"],
                               sp=x["evs"], stats=[], maxhp=0))
        teams.append(dict(sheets=sheets, brought=[b for b in brought[s] if b >= 0], label=labels[s],
                          player=f"p{s + 1}"))
    revealed = dict(item=set(), ability=set())
    boards, steps, decisions = [], [], []
    last_v = {}
    for t, r in enumerate(decs):
        proj = r["projection"]
        views = dict(truth=_view(proj, None, revealed), p0=_view(proj, 0, revealed), p1=_view(proj, 1, revealed))
        boards.append(dict(t=t, turn=r["turn"], phase={"preview": 0, "move": 1, "switch": 2}.get(r["phase"], 1),
                           views=views))
        for s in range(2):
            act = [None, None]
            for p in proj["sides"][s]["pokemon"]:
                if p["slot"] and p["b"] >= 0:
                    act["ab".index(p["slot"][-1])] = s * 4 + p["b"]
            if any(x is not None for x in act):
                w.tr.set_active(s, act)
        hp = [sum(p["hp"] / max(p["maxhp"], 1) for p in side["pokemon"] if p["b"] >= 0)
              if any(p["b"] >= 0 for p in side["pokemon"]) else 4.0 for side in proj["sides"]]   # preview: all 4 full
        start = len(protocol)
        ev = [dict(x) for x in r["events"]]
        for x in ev:
            ln = w.line(x)
            x["line"] = len(protocol) if ln is not None else None
            if ln is not None:
                protocol.append(ln)
        w.end_step()
        _reveal(revealed, ev)
        acts, vals, hd = [None, None], [None, None], [False, False]
        for s in range(2):
            ch = r["choices"][s]
            if not ch:
                continue
            hd[s] = True
            lbl = _choice_label(ch, proj, s, sets)
            v = math.tanh((hp[s] - hp[1 - s]) / 2)
            kind = "preview" if ch.startswith("team") else "move"
            dd = dict(_synthetic_policy(lbl, kind, f"{bid}/{t}/{s}"), t=t, seat=s, value=round(v, 4),
                      chosen=dict(label=lbl, a=0, b=0), synthetic=True)
            dd["value_delta"] = round(v - last_v[s], 4) if s in last_v else None
            last_v[s] = v
            decisions.append(dd)
            acts[s], vals[s] = lbl, round(v, 4)
        turn = next((x["v1"] for x in ev if x["kind"] == "TURN"), r["turn"])
        done = final is not None and t == len(decs) - 1
        if done:
            win = {"p1": 0, "p2": 1}.get(final["winner"])
            protocol += PO.battle_end(win, labels)
        steps.append(dict(t=t, turn=turn, has_dec=hd, actions=acts, value=vals,
                          reward=[0.0, 0.0] if not done else [1.0 if final["winner"] == "p1" else -1.0 if final["winner"] == "p2" else 0.0,
                                                              1.0 if final["winner"] == "p2" else -1.0 if final["winner"] == "p1" else 0.0],
                          done=done, hp=[round(x, 3) for x in hp], remaining=[sd["pokemonLeft"] for sd in proj["sides"]],
                          err=0, events=ev, lines=[start, len(protocol)], overflow=0, board=t))
    if final:
        proj = final["projection"]
        boards.append(dict(t=len(decs), turn=final["turns"], phase=3, views=dict(
            truth=_view(proj, None, revealed), p0=_view(proj, 0, revealed), p1=_view(proj, 1, revealed))))
        hp = [sum(p["hp"] / max(p["maxhp"], 1) for p in side["pokemon"] if p["b"] >= 0) for side in proj["sides"]]
        steps[-1]["hp"] = [round(x, 3) for x in hp]
        steps[-1]["remaining"] = [sd["pokemonLeft"] for sd in proj["sides"]]
    winner = final["winner"] if final else ""
    outcome = "win" if winner == "p1" else "loss" if winner == "p2" else ("draw" if final else "unfinished")
    vals = [d["value"] for d in decisions if d["seat"] == 0]
    meta = dict(id=bid, update=0, opponent="oracle-random", opp_kind=0, env=0, learner_seat=0, source="oracle",
                synthetic_policy=True, players=labels, outcome=outcome, turns=final["turns"] if final else decs[-1]["turn"],
                end_reason="ko" if final and winner else "tie" if final else "none", err_flags=0, errors=[],
                has_events=True, has_belief=False, events_overflow=0, steps=len(steps), finished=final is not None,
                ps_battle_id=h["battle_id"], format_version=R.FORMAT_VERSION)
    battle = dict(meta=meta, teams=teams, protocol=protocol, steps=steps, boards=boards, decisions=decisions,
                  beliefs=[])
    row = dict(id=bid, update=0, opponent="oracle-random", opp_kind=0, env=0, learner_seat=0, outcome=outcome,
               turns=meta["turns"], steps=len(steps), end_reason=meta["end_reason"], err_flags=0, errors=[],
               events_overflow=0, team_l=[x["species"] for x in sets[0]], team_o=[x["species"] for x in sets[1]],
               brought_l=[x for x in bspecies[0] if x], brought_o=[x for x in bspecies[1] if x],
               megas=[int(any(e["kind"] == "MEGA" and e["actor"] // 4 == s for st in steps for e in st["events"]))
                      for s in range(2)],
               entropy_norm=None, min_value=min(vals) if vals else None,
               max_value_swing=max((abs(a - b) for a, b in zip(vals[1:], vals)), default=0.0), values=vals,
               file=f"u0/{bid}.battle.json")
    return battle, row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", nargs="+", help="oracle trace directories (shard-*.ndjson.zst)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args(argv)
    from harness.corpus import iter_battles, shard_files
    d = os.path.join(a.out, "replays", "u0")
    os.makedirs(d, exist_ok=True)
    rows = []
    for tdir in a.traces:
        for shard in shard_files(tdir):
            for recs in iter_battles(shard):
                if len(rows) >= a.n:
                    break
                bid = f"oracle-{recs[0]['battle_id']}"
                battle, row = battle_from_trace(recs, bid)
                with open(os.path.join(d, f"{bid}.battle.json"), "w") as f:
                    json.dump(battle, f, separators=(",", ":"))
                rows.append(row)
    with open(os.path.join(a.out, "replays", "index.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out, "train_log.jsonl"), "w") as f:
        f.write(json.dumps(dict(update=1, pg_loss=0.0, v_loss=0.0, entropy=1.0, ts=0)) + "\n")
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(dict(recipe="oracle_fixture", env="oracle"), f)
    print(f"{len(rows)} battles -> {a.out}")


if __name__ == "__main__":
    main()
