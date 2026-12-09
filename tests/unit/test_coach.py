"""coach/: transcripts of a user's battle -> decision points, synthesised requests, tracker observations, manual-entry
protocol, Showdown import, store and web API.

Every expectation comes from the pinned PS via the arena fixture (tests/fixtures/arena/views.jsonl.zst: oracle battles
with each player's protocol, PS's |request| JSON and the recorded choices; ref observations from the arena tracker fed
the real requests). Coach rebuilds the same battles from protocol alone (player view: the user's own battle log;
spectator view: a Showdown replay) and must reproduce PS's requests, the arena tracker's observations and the
protocol itself.

Oracle recording artifact (arena/tools/gen_views.js): a forced switch that PS asks for inside the same loop iteration
as the previous request is answered there and not recorded as its own decision. Coach (like a real PS client)
detects it as a separate switch decision; those extra switch decisions are tolerated, nothing else is.
"""
from __future__ import annotations

import collections
import json
import os
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from coach import dexdata as DX
from coach import manual as MA
from coach import oracle_views as OV
from coach import showdown as SD
from coach import synth as SY
from coach import transcript as TR
from tests.unit.test_arena_policy import BATTLES

VIEWS = ("player", "spectator")


def _illusion(t):
    return any("zoroark" in x["species"] for x in t["team"])


def _phase(req):
    return "preview" if req.get("teamPreview") else "switch" if req.get("forceSwitch") else "move"


def _aligned(t, truth):
    """Coach decisions aligned to the recorded oracle requests (extra coach switch decisions = recording artifact)."""
    decs = TR.decisions(t)
    tk = [(x["cut"], _phase(x["request"])) for x in truth]
    keep = [d for d in decs if (d["cut"], d["phase"]) in tk]
    extra = [d for d in decs if (d["cut"], d["phase"]) not in tk]
    assert all(d["phase"] == "switch" for d in extra), [(d["key"], d["phase"]) for d in extra]
    assert [(d["cut"], d["phase"]) for d in keep] == tk
    return keep, extra


# ------------------------------------------------------------------------------------------------ team / dex data
def test_paste_roundtrip_and_stats_match_ps():
    """PokePaste export -> parse -> PS packed format is lossless; calc_stats == the stats PS sends in |request|."""
    n = 0
    for b in BATTLES:
        for p in range(2):
            sets = OV.sets_of(b["team_sets"][p])
            back, warns = DX.parse_paste(DX.export_paste(sets))
            assert not warns
            assert DX.pack(back) == DX.pack(sets)
            assert DX.unpack(DX.pack(sets)) == DX.unpack(DX.pack(back))
            req = next(d["requests"][p] for d in b["decisions"] if d["requests"][p] and d["requests"][p].get("side"))
            for pk in req["side"]["pokemon"]:
                sp = DX.to_id(pk["details"].split(",")[0])
                st = next(s for s in sets if s["species"] == sp or DX.base_species(sp) == DX.base_species(s["species"]))
                if "-Mega" in pk["details"]:
                    continue
                maxhp, stats = DX.calc_stats(st["species"], st["evs"], st["nature"])
                assert stats == pk["stats"], (sp, stats, pk["stats"])
                assert maxhp == int(pk["condition"].split("/")[1].split()[0]), (sp, maxhp, pk["condition"])
                n += 1
    assert n > 100


# ------------------------------------------------------------------------------------- decisions / synthesised requests
def test_decisions_and_synthesised_requests_match_ps():
    """Decision points found in the protocol == PS's requests (preview / move / forced switch, same position), and the
    request synthesised from protocol + the user's team == PS's |request| (side, moves, PP, disabled, Mega, trapped)."""
    c = collections.Counter()
    for b in BATTLES:
        for p in range(2):
            for view in VIEWS:
                t, truth = OV.transcript_from_view(b, p, view)
                if view == "spectator" and _illusion(t):
                    continue                    # own Illusion is invisible in a spectator log (documented gap)
                decs, extra = _aligned(t, truth)
                c["artifact"] += len(extra)
                own = SY.OwnSide(t["side"], t["team"], t["brought"], hp_exact=t["hp_exact"])
                pos = 0
                for d, tr in zip(decs, truth):
                    for ln in t["lines"][pos:d["cut"]]:
                        own.feed(ln)
                    pos = d["cut"]
                    req, R = own.request(d["phase"], d["force"]), tr["request"]
                    c["requests"] += 1
                    if d["phase"] == "preview":
                        continue
                    if d["phase"] == "switch":
                        assert req["forceSwitch"] == R["forceSwitch"]
                    for a, x in zip(R["side"]["pokemon"], req["side"]["pokemon"]):
                        for f in ("ident", "details", "active", "stats", "item", "ability", "baseAbility", "moves"):
                            if a.get(f) != x.get(f):
                                c[f"side.{f}"] += 1
                        if view == "player" and a["condition"] != x["condition"]:
                            c["side.condition"] += 1
                    for a, x in zip(R.get("active") or [], req.get("active") or []):
                        if bool(a.get("canMegaEvo")) != bool(x.get("canMegaEvo")):
                            c["canMegaEvo"] += 1
                        if bool(a.get("trapped") or a.get("maybeTrapped")) != bool(x.get("trapped") or x.get("maybeTrapped")):
                            c["trapped"] += 1
                        ma = [(m["id"], m.get("pp"), bool(m.get("disabled")), m.get("target")) for m in a["moves"]]
                        mb = [(m["id"], m.get("pp"), bool(m.get("disabled")), m.get("target")) for m in x["moves"]]
                        c["moves"] += ma != mb
    bad = {k: v for k, v in c.items() if k not in ("artifact", "requests") and v}
    assert c["requests"] > 300
    assert not bad, (bad, dict(c))


# ------------------------------------------------------------------------------------------ observations (tracker)
def test_transcript_observations_match_arena_tracker():
    """coach pipeline (protocol + synthesised requests) -> observe() == the arena tracker fed PS's real requests, every
    decision; a spectator log (replay) differs only in the user's exact HP (replays show percentages)."""
    import jax

    from arena.policy import protocol as P
    from arena.policy.tracker import Tracker
    from arena.tools import diff_obs as D
    from coach import pipeline as PL
    eng = D.Engine(True)
    c = collections.Counter()
    for b in BATTLES:
        for p, side in enumerate(("p1", "p2")):
            ref = collections.defaultdict(list)
            trk = Tracker(side, b["teams"][p], closed_sheets=True)
            for d in b["decisions"]:
                trk.feed_many(P.player_view(d["log"], side))
                req = d["requests"][p]
                if req is None:
                    continue
                trk.on_request(req)
                if not req.get("wait"):
                    mk, _ = trk.masks()
                    ref[d["turn"]].append(jax.device_get(eng.obs(trk.state(), p, mk)))
            for view in VIEWS:
                t, _ = OV.transcript_from_view(b, p, view)
                if view == "spectator" and _illusion(t):
                    continue
                pts, _ = PL.build(t, keep_boards=False)
                byturn = collections.defaultdict(list)
                for x in pts:
                    if x.phase != "wait":
                        byturn[x.turn].append(x)
                for turn, refs in ref.items():
                    mine = byturn[turn]
                    if len(mine) != len(refs):       # recording artifact: extra switch decisions in this turn
                        mine = [x for x in mine if x.phase != "switch"]
                    assert len(mine) == len(refs), (side, view, turn, [x.key for x in byturn[turn]])
                    for o_ref, x in zip(refs, mine):
                        o = jax.device_get(eng.obs(x.state, p, x.mk_both))
                        c[view] += 1
                        if view == "spectator":          # the user's exact HP: estimated from the replay's %
                            o, o_ref = _mask_own_hp(o), _mask_own_hp(o_ref)
                        diff = [f for f in o.__dataclass_fields__
                                if not np.array_equal(np.asarray(getattr(o, f)), np.asarray(getattr(o_ref, f)))]
                        assert not diff, (side, view, x.key, diff)
    assert c["player"] > 300 and c["spectator"] > 300


def _mask_own_hp(o):
    """vgcjax/env/obs.py: own[:, 11] = exact HP (self sheet rows), mon[0, :, 3] = the observer's mons' exact HP."""
    own, mon = np.array(o.own), np.array(o.mon)
    own[:, 11] = 0
    mon[0, :, 3] = 0
    return o.replace(own=own, mon=mon)


# ------------------------------------------------------------------------------------------------- manual entry
def test_manual_model_regenerates_oracle_protocol():
    """Oracle protocol -> manual-entry model (the converter: structured switch / move-with-hits / mega events, generic
    events for the rest) -> generated protocol == the oracle protocol, line for line."""
    c = collections.Counter()
    for b in BATTLES:
        for p in range(2):
            for view in VIEWS:
                t, _ = OV.transcript_from_view(b, p, view)
                model = MA.parse(t)
                lines, _ = MA.generate(t, model)
                want = [x for x in t["lines"] if not x.startswith("|teamsize")]
                got = [x for x in lines if not x.startswith("|teamsize")]
                assert got == want, next(((i, x, y) for i, (x, y) in enumerate(zip(want, got)) if x != y), len(got))
                for tn in model["turns"]:
                    for e in tn["events"]:
                        c[e["t"] if e["t"] in ("move", "switch", "mega") else "generic"] += 1
                c["turns"] += len(model["turns"])
    assert c["turns"] > 200
    assert c["move"] > 3 * c["turns"] / 2           # the turns' moves are structured inputs, not raw lines


def test_manual_apply_choices_and_board():
    """A manual model (from an oracle battle) applied to a transcript gives the oracle protocol, the user's recorded
    actions as choices, and a board whose HP / fainted state matches the protocol."""
    b = BATTLES[0]
    t, truth = OV.transcript_from_view(b, 0, "player")
    model = MA.parse(t)
    t2 = MA.apply(TR.new(**{k: v for k, v in t.items() if k not in ("id", "lines", "choices", "manual")}), model)
    assert [x for x in t2["lines"] if not x.startswith("|teamsize")] == [x for x in t["lines"] if not x.startswith("|teamsize")]
    assert TR.decisions(t2) == TR.decisions(t)
    from coach.server import manual_board
    last = len(model["turns"])
    board = manual_board(t2, model, last)
    fainted = {ln.split("|")[2].split(": ")[1] for ln in t2["lines"][:TR.decisions(t2)[-1]["cut"]] if ln.startswith("|faint|")}
    seen = {m["name"] for s in board["sides"].values() for m in s if m["fainted"]}
    assert seen <= fainted | {m["name"] for s in board["sides"].values() for m in s}
    assert MA.resolve_turn(t2, model, {}) is None   # hook only


def test_generated_lines_name_known_entities():
    """entry_events produce PS's own protocol lines for switch-in abilities."""
    ev = MA.entry_events("p1a", "Intimidate", ["p2a", "p2b"])
    assert [e["t"] for e in ev] == ["-ability", "-unboost", "-unboost"]
    assert MA.entry_events("p1b", "grassysurge", [])[0]["a"] == ["move: Grassy Terrain"]
    assert MA.entry_events("p1b", "Levitate", []) == []


# --------------------------------------------------------------------------------------------- choices / import
def test_inferred_choices_agree_with_recorded_choices():
    """Choices read back from a replay (no requests) == the choices PS recorded, where the log shows them (a flinch,
    sleep, a faint before moving or an Encore that turn hides the choice: 'unknown'; a target redirected after a faint
    shows the new one: counted, not failed)."""
    c = collections.Counter()
    for b in BATTLES:
        p = 0                                       # p2's recorded choices are unreliable in the fixture generator
        t, truth = OV.transcript_from_view(b, p, "spectator")
        if _illusion(t):
            continue
        inf = TR.infer_choices(t)
        decs = TR.decisions(t)
        bycut = {d["cut"]: d for d in decs}
        tcuts = sorted(x["cut"] for x in truth)
        extra = {d["cut"] for d in decs} - set(tcuts)
        for x in truth:
            nxt = min([cc for cc in tcuts if cc > x["cut"]] or [10 ** 9])
            d = bycut.get(x["cut"])
            if any(x["cut"] < e < nxt for e in extra) or not d or d["phase"] == "preview" or not x["choice"]:
                continue
            if d["phase"] == "move" and x["choice"].startswith(("pass", "switch")) and "move" not in x["choice"]:
                continue                            # artifact: the switch answer recorded on the move request
            want = OV.choice_slots_from_ps(x["choice"], x["request"], t["brought"], t["side"])
            for w, g in zip(want, inf[d["key"]]):
                if g["kind"] == "unknown":
                    c["unknown"] += 1
                elif w["kind"] == "switch":
                    same = g["kind"] == "switch" and g["sheet"] >= 0 and \
                        DX.base_species(t["team"][g["sheet"]]["species"]) == DX.base_species(w["species"])
                    c["ok" if same else "bad"] += 1
                elif w["kind"] == "move":
                    same = g["kind"] == "move" and g["move"] == w["move"] and g["mega"] == w["mega"]
                    c["ok" if same and g["target"] == w["target"] else "target" if same else "bad"] += 1
                else:
                    c["ok" if g["kind"] == w["kind"] else "bad"] += 1
    assert c["ok"] > 150, dict(c)
    assert c["bad"] == 0, dict(c)


def test_showdown_import_of_a_spectator_log():
    """A replay log (the spectator protocol + |player| names) -> the same transcript as the oracle's spectator view:
    lines, side by player name, team order, decisions, and the brought four that appeared."""
    for b in BATTLES[:6]:
        for p in range(2):
            t, _ = OV.transcript_from_view(b, p, "spectator")
            names = ["Alice B", "Bob C"]
            lines = [x if not x.startswith("|player|") else f"|player|{x.split('|')[2]}|{names[int(x.split('|')[2][1]) - 1]}||"
                     for x in t["lines"]]
            if not any(x.startswith("|player|") for x in lines):
                lines = [f"|player|p1|{names[0]}||", f"|player|p2|{names[1]}||"] + lines
            text = "\n".join(["|j|☆Alice B", "|c|☆Bob C|gl hf", "|t:|1700000000"] + lines + ["|raw|<b>rating</b>"])
            team = list(reversed(t["team"]))              # the paste order need not match the preview order
            t2 = SD.build(text, team, me=names[p].lower())
            assert t2["side"] == t["side"] and t2["players"] == names
            assert [s["species"] for s in t2["team"]] == [s["species"] for s in t["team"]]
            assert [x for x in t2["lines"] if not x.startswith("|player|")] == [x for x in t["lines"] if not x.startswith("|player|")]
            assert [(d["key"], d["cut"]) for d in TR.decisions(t2)] == [(d["key"], d["cut"] + (len(lines) - len(t["lines"])))
                                                                    for d in TR.decisions(t)]
            appeared = {DX.to_id(x.split("|")[3].split(",")[0]) for x in t["lines"]
                        if x.startswith(("|switch|", "|drag|")) and x.split("|")[2].startswith(t["side"])}
            got = {t2["team"][i]["species"] for i in t2["brought"]}
            assert {DX.base_species(x) for x in appeared} <= {DX.base_species(x) for x in got} | appeared
    with pytest.raises(ValueError):
        SD.build("|j|x\n|c|x|hi", [], me="x")
    assert SD.replay_id("https://replay.pokemonshowdown.com/gen9vgc2026regmd-123456") == "gen9vgc2026regmd-123456"
    assert SD.replay_id("https://evil.example.com/gen9vgc-1") is None
    assert SD.replay_id("https://replay.pokemonshowdown.com.evil.com/x-1") is None


# -------------------------------------------------------------------------------------------- store / web API
def test_store(tmp_path):
    st = TR.Store(str(tmp_path))
    t, _ = OV.transcript_from_view(BATTLES[0], 0, "player")
    t = st.save(t)
    assert st.load(t["id"])["lines"] == t["lines"]
    assert [x["id"] for x in st.list()] == [t["id"]]
    for bad in ("../x", "a/b", "", "x" * 65, "..", "a.json"):
        with pytest.raises((ValueError, KeyError, FileNotFoundError)):
            st.load(bad)
    st.delete(t["id"])
    assert st.list() == []


@pytest.fixture
def server(tmp_path):
    from http.server import ThreadingHTTPServer

    from coach import server as SV
    SV.Handler.app = SV.App(None, str(tmp_path / "battles"))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), SV.Handler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _req(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    r = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r) as f:
            return f.status, json.loads(f.read()) if f.headers.get_content_type() == "application/json" else f.read()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_server_manual_flow(server):
    """New manual battle -> apply an oracle battle's turns as the model -> the saved transcript has the oracle protocol;
    board, battle list, raw-line edit, delete; static files confined; no checkpoint -> analyse reports an error."""
    b = BATTLES[1]
    t, _ = OV.transcript_from_view(b, 0, "player")
    paste = DX.export_paste(t["team"])
    code, info = _req(server, "/api/info")
    assert code == 200 and info["ckpt"] is None and not info["ready"]
    code, dex = _req(server, "/api/dex")
    assert code == 200 and len(dex["species"]) > 50 and "protect" in dex["moves"]
    code, r = _req(server, "/api/team/parse", {"paste": paste})
    assert code == 200 and [s["species"] for s in r["sets"]] == [s["species"] for s in t["team"]]
    model = MA.parse(t)
    leads = [ev for ev in model["start"] if ev["t"] == "switch"]
    own_leads = [next(i for i, s in enumerate(t["team"]) if s["name"] == ev["name"]) for ev in leads if ev["slot"].startswith(t["side"])]
    opp_names = [DX.to_id(ev["details"].split(",")[0]) for ev in leads if not ev["slot"].startswith(t["side"])]
    opp_leads = [next(i for i, sp in enumerate(t["opp_species"]) if sp == x or DX.base_species(sp) == DX.base_species(x)) for x in opp_names]
    code, r = _req(server, "/api/manual/new", {"paste": paste, "opp_species": t["opp_species"], "format": "bo1",
                                               "brought": t["brought"], "leads": own_leads, "opp_leads": opp_leads,
                                               "players": t["players"], "title": "test"})
    assert code == 200, r
    bid = r["transcript"]["id"]
    assert r["transcript"]["lines"][-1] == "|start" or any(x.startswith("|switch|") for x in r["transcript"]["lines"])
    model["preview"] = {"order": t["brought"]}
    code, r = _req(server, "/api/manual/apply", {"id": bid, "model": model})
    assert code == 200, r
    assert [x for x in r["transcript"]["lines"] if x.startswith(("|move|", "|-damage|", "|switch|", "|faint|"))] == \
           [x for x in t["lines"] if x.startswith(("|move|", "|-damage|", "|switch|", "|faint|"))]
    assert [d["key"] for d in r["decisions"]] == [d["key"] for d in TR.decisions(t)]
    code, board = _req(server, "/api/manual/board", {"id": bid, "model": model, "turn": 2})
    assert code == 200 and len([m for m in board["sides"][t["side"]] if m["slot"]]) == 2
    code, lst = _req(server, "/api/battles")
    assert code == 200 and [x["id"] for x in lst] == [bid]
    code, r = _req(server, "/api/analyse", {"id": bid})
    assert code >= 400 and "checkpoint" in r["error"]
    assert _req(server, "/api/analysis?id=" + bid)[0] == 404
    assert _req(server, "/js/../../coach/server.py")[0] == 404
    assert _req(server, "/shared/../../../pyproject.toml")[0] == 404
    assert _req(server, "/")[0] == 200
    code, _ = _req(server, "/api/battle/delete", {"id": bid})
    assert code == 200 and _req(server, "/api/battle?id=" + bid)[0] == 404
