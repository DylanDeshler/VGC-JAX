"""Differential validation of the policy client's tracker (arena/policy/tracker.py) against the engine's own
observation of PS's omniscient state, on oracle battles from arena/tools/gen_views.js.

For every decision k of every battle and each side with a request to answer:
  reference  observe(from_ps_snapshot(snap_k), side) with api.legal_masks of that state (team preview: the engine's
             init state of the battle's teams); its PublicEvents ring holds the tracker's records with refs mapped to
             the true brought indices (the reducer itself is checked separately against oracle/lib/protocol.js below),
             and the Bo1 reveals are folded from them by vgcjax/battle/revealed.py
  tracker    Tracker fed the side's view of the protocol (its own half of each |split| block) and its request
  reducer    the tracker's string records == protocol.js's `events` (public fields), refs compared as
             side_rel * 6 + sheet index (the observation frame)
  masks      the request masks' legal joint actions == the oracle's acceptance-enumerated pairs (support.js
             legalForBattle, with --legal)
Mismatches are counted per Obs field and column (MON_FIELDS / sheet / own / meta names).

    PS_ROOT=../ps-server node arena/tools/gen_views.js --n 50 --seed 1 --legal 1 --out /tmp/views.jsonl
    MEM_CAP_GB=10 bash scripts/memguard.sh uv run python -m arena.tools.diff_obs /tmp/views.jsonl [--closed 1]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys

import numpy as np

from arena.policy import masks as MK
from arena.policy import protocol as P
from arena.policy.tracker import Tracker

META = ["phase", "turn", "turns_to_cap", "mega_available", "must0", "must1", "mid_turn", "opp_mega_used"]
SHEET = ["species", "item", "ability", "nature", "gender", "m0", "m1", "m2", "m3", "brought", "revealed", "known"]
OWN = ["atk", "def", "spa", "spd", "spe", "sp_hp", "sp_atk", "sp_def", "sp_spa", "sp_spd", "sp_spe", "hp", "maxhp",
       "pp0", "pp1", "pp2", "pp3", "brought_pos"]
EVENTS = ["t", "kind", "actor", "target", "move", "v1", "v2", "flags"]


def col_names(field):
    from vgcjax.env.obs import MON_FIELDS, VOL_FIELDS
    from vgcjax.data import ids
    side = ["left", "fainted", "mega_used"] + list(ids.CONDITIONS[ids.SIDE_BASE:ids.SIDE_END])
    fld = ["weather", "weather_turns", "terrain", "terrain_turns"] + \
        [f"pw_{c}" for c in ids.CONDITIONS[ids.PW_BASE:ids.PW_END]] + [f"pw_{c}_turns" for c in ids.CONDITIONS[ids.PW_BASE:ids.PW_END]]
    return {"meta": META, "sheet": SHEET, "own": OWN, "mon": list(MON_FIELDS), "events": EVENTS, "side": side,
            "field": fld, "vol": list(VOL_FIELDS)}.get(field)


class Engine:
    def __init__(self, closed: bool):
        import jax
        from vgcjax.config import EngineConfig
        from vgcjax.core.dex import load_dex
        from vgcjax.env import api
        from vgcjax.env import obs as O
        self.cfg = EngineConfig(stage="impl", max_turns=40, closed_sheets=closed, events=True)
        self.dex = load_dex("impl")
        cfg, dex = self.cfg, self.dex
        self.ref_obs = jax.jit(lambda st, p: api.observe(st, p, cfg, dex))
        self.masks = jax.jit(lambda st: api.legal_masks(st, cfg, dex))
        self.obs = jax.jit(lambda st, p, mk: O.observe(st, p, cfg, mk))
        from arena.policy.tracker import _rev_update
        self.rev_update = _rev_update


def reference_state(eng, b, d, trk: Tracker):
    """from_ps_snapshot state (or the preview init state) with the tracker's records mapped to true refs."""
    import jax
    from vgcjax.battle import init as INIT
    from vgcjax.battle import state as S
    from vgcjax.battle.snapshot import from_ps_snapshot
    from vgcjax.interop.team import team_from_sets
    if d["phase"] == "preview":
        st = jax.tree_util.tree_map(np.array, INIT.init(team_from_sets(b["team_sets"])))
        st.team.gender[...] = trk.team["gender"]
        return st
    st = jax.tree_util.tree_map(np.array, from_ps_snapshot(d["snap"], b["team_sets"]))
    # from_ps_snapshot leaves Sides.mega_used False (PS keeps no side flag: Champions clears canMegaEvo instead); the
    # engine sets it at the Mega (effects/mega.py). Reference: a side whose mon is in a Mega forme has used it.
    for s, side in enumerate(d["snap"]["state"]["sides"]):
        st.sides.mega_used[s] = any(re.search(r"mega[xyz]?$", P.to_id(str(pk.get("species", "")).split(":")[-1]))
                                  for pk in side["pokemon"])
    # side conditions (and their extensions) come from from_ps_snapshot itself (vgcjax/battle/snapshot.py)
    true_b = [{int(sh): bb for bb, sh in enumerate(st.sides.brought_sheet_idx[s])} for s in range(2)]

    def remap(r, is_side):
        if r < 0 or is_side:
            return r
        s, bt = r // 4, r % 4
        if bt >= len(trk.mons[s]):
            return -1
        return s * 4 + true_b[s].get(trk.mons[s][bt].sheet, bt)
    from vgcjax.battle import events as EV
    recs = []
    for r in trk.records:
        side_kind = r[1] in (EV.EV_SIDESTART, EV.EV_SIDEEND)
        recs.append([r[0], r[1], remap(r[2], side_kind), remap(r[3], False)] + r[4:])
    n = len(recs)
    rev = np.asarray(S.pack_revealed(S.empty_revealed()))
    lo = 0
    while lo < n or lo == 0:
        hi = min(n, lo + S.NE)
        buf = np.zeros((S.NE, 8), np.int16)
        for a in range(max(0, hi - S.NE), hi):
            buf[a % S.NE] = np.asarray(recs[a]).astype(np.int16)
        st.events.buf[...] = buf
        st.events.count[...] = hi
        st.events.fin[...] = hi
        st.events.rev[...] = rev
        if eng.cfg.closed_sheets and hi > lo:
            rev = eng.rev_update(st, lo, hi)
        st.events.rev[...] = rev
        lo = hi
        if n == 0:
            break
    return st


def oracle_events_frame(evs, snap_ident, p):
    """protocol.js records (refs side*4 + true brought index) -> observation-frame refs."""
    out = []
    for e in evs:
        e = dict(e)
        for key in ("actor", "target"):
            r = e[key]
            if key == "actor" and e["kind"] in ("SIDESTART", "SIDEEND"):
                continue
            if r >= 0:
                s = r // 4
                e[key] = (s ^ p) * 6 + snap_ident[s][r % 4]["sheet"]
        out.append(e)
    return out


def tracker_events_frame(recs, trk: Tracker, p):
    out = []
    for e in recs:
        e = P.public(e)
        for key in ("actor", "target"):
            r = e[key]
            if key == "actor" and e["kind"] in ("SIDESTART", "SIDEEND"):
                continue
            if r >= 0:
                s = r // 4
                e[key] = (s ^ p) * 6 + trk.mons[s][r % 4].sheet
        out.append(e)
    return out


def _norm_ev(e):
    e = dict(e)
    for k in ("v1", "v2"):
        if isinstance(e.get(k), float) and e[k].is_integer():
            e[k] = int(e[k])
    return e


def run(path, closed=True, max_battles=0, verbose=False):
    import jax
    eng = Engine(closed)
    counts = collections.Counter()
    counts_ill = collections.Counter()                 # the same, in battles with an Illusion holder
    n_dec_ill = n_exact_ill = 0
    samples = collections.defaultdict(list)
    n_dec = n_ev = ev_bad = n_mask = mask_bad = n_exact = 0
    unknown = collections.Counter()
    for bi, line in enumerate(open(path)):
        if max_battles and bi >= max_battles:
            break
        b = json.loads(line)
        ill = "|Illusion|" in "".join(b["teams"])
        for p, side in enumerate(("p1", "p2")):
            trk = Tracker(side, b["teams"][p], closed_sheets=closed)
            ident = None
            n_seen = 0
            for d in b["decisions"]:
                view = P.player_view(d["log"], side)
                trk.feed_many(view)
                # reducer vs protocol.js for this chunk
                new = trk.records_str[n_seen:]
                n_seen = len(trk.records_str)
                if d.get("snap"):
                    ident = d["snap"]["ident"]
                if ident is not None and d["events"]:
                    want = [_norm_ev(e) for e in oracle_events_frame(d["events"], ident, p) if e["kind"] != "UNKNOWN"]
                    got = [_norm_ev(e) for e in tracker_events_frame(new, trk, p)]
                    n_ev += len(want)
                    if want != got:
                        ev_bad += 1
                        if len(samples["events_reducer"]) < 5:
                            samples["events_reducer"].append(dict(battle=bi, k=d["k"], side=side,
                                                                  want=want[:40], got=got[:40]))
                req = d["requests"][p]
                if req is None:
                    continue
                trk.on_request(req)
                if req.get("wait"):
                    continue
                n_dec += 1
                st_t = trk.state()
                mk_t, mk_side = trk.masks()
                o_t = jax.device_get(eng.obs(st_t, p, mk_t))
                st_r = reference_state(eng, b, d, trk)
                o_r = jax.device_get(eng.ref_obs(st_r, p))
                exact = all(np.array_equal(np.asarray(getattr(o_t, f)), np.asarray(getattr(o_r, f)))
                            for f in o_r.__dataclass_fields__)
                n_exact += exact
                n_dec_ill += ill
                n_exact_ill += exact and ill
                for field in o_r.__dataclass_fields__:
                    a, r = np.asarray(getattr(o_t, field)), np.asarray(getattr(o_r, field))
                    if a.shape != r.shape:
                        counts[(field, "shape")] += 1
                        continue
                    if np.array_equal(a, r):
                        continue
                    names = col_names(field)
                    diff = np.argwhere(a != r)
                    cols = sorted({int(x[-1]) for x in diff}) if names else [None]
                    for c in cols:
                        key = (field, names[c] if names and c < len(names) else c)
                        counts[key] += 1
                        counts_ill[key] += ill
                        if len(samples[key]) < 3:
                            sel = diff[diff[:, -1] == c] if c is not None else diff
                            samples[key].append(dict(battle=bi, k=d["k"], turn=d["turn"], side=side,
                                                     at=sel[:4].tolist(),
                                                     tracker=[int(a[tuple(x)]) for x in sel[:4]],
                                                     ref=[int(r[tuple(x)]) for x in sel[:4]]))
                if d.get("legal") and d["legal"][p]["kind"] in ("move", "switch"):
                    n_mask += 1
                    want = {a0 * 29 + a1 for a0, a1 in d["legal"][p]["pairs"]}
                    got = set(np.flatnonzero(MK.joint_legal(mk_side)).tolist())
                    if want != got:
                        mask_bad += 1
                        if len(samples["mask_vs_oracle"]) < 5:
                            samples["mask_vs_oracle"].append(dict(battle=bi, k=d["k"], side=side,
                                                                  extra=sorted(got - want)[:10],
                                                                  missing=sorted(want - got)[:10]))
            for u in trk.unknown:
                unknown[u.split("|")[1] if "|" in u else u] += 1
        if verbose:
            print(f"battle {bi}: decisions so far {n_dec}, mismatching fields {sum(counts.values())}", flush=True)
    return dict(decisions=n_dec, decisions_exact=n_exact, mismatches={f"{k[0]}.{k[1]}": v for k, v in counts.most_common()},
                illusion_battles=dict(decisions=n_dec_ill, decisions_exact=n_exact_ill,
                                      mismatches={f"{k[0]}.{k[1]}": v for k, v in counts_ill.most_common() if v}),
                reducer=dict(chunks_bad=ev_bad, records=n_ev), masks=dict(decisions=n_mask, bad=mask_bad),
                unknown_lines=dict(unknown.most_common(20)),
                samples={(k if isinstance(k, str) else f"{k[0]}.{k[1]}"): v for k, v in samples.items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("views")
    ap.add_argument("--closed", type=int, default=1)
    ap.add_argument("--max-battles", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.views, bool(a.closed), a.max_battles, a.verbose)
    samples = res.pop("samples")
    print(json.dumps(res, indent=1, default=str))
    if a.samples:
        for k, v in samples.items():
            for x in v[:a.samples]:
                print(k, json.dumps(x, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
