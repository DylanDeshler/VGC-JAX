"""coach web app: stdlib HTTP server on 127.0.0.1 (JSON API + static pages).

    MEM_CAP_GB=8 bash scripts/memguard.sh uv run python -m coach serve --ckpt run:<dir>[@u] --port 8770

The policy (arena/policy/agent.py, CPU, batch 1 for the belief chain and batched for the policy pass) is loaded in a
background thread at start; analyses run one at a time. Saved battles: JSON under --battles (default
coach/battles/, gitignored). Static files: coach/web/ (pages) and train/dash/web/ (shared style, battle_ui.js,
sprites from train/dash/fetch_assets.py) under /shared/ and /assets/.

API (JSON):
  GET  /api/info                       checkpoint, readiness, timings
  GET  /api/dex                        species / moves / items / abilities / natures of the format
  GET  /api/battles                    saved battles
  GET  /api/battle?id=                 transcript + derived: decisions, model (manual / parsed), warnings
  POST /api/battle                     save a transcript (partial fields merge into the saved one)
  POST /api/battle/delete              {id}
  POST /api/team/parse                 {paste} -> {sets, warnings, errors}
  POST /api/import/showdown            {url | text, paste, me, side} -> saved transcript
  POST /api/manual/new                 {paste, opp_species, format, opp_paste, players, side, leads, brought,
                                        opp_leads, title} -> saved transcript (lead switch-ins generated)
  POST /api/manual/apply               {id, model} -> regenerate lines / choices from the model, save
  POST /api/manual/board               {id, model, turn} -> who is where, HP, status, revealed moves before `turn`
  POST /api/analyse                    {id} -> analysis (cached as <id>.analysis.json; suffix-only recompute)
  GET  /api/analysis?id=               the cached analysis
"""
from __future__ import annotations

import json
import mimetypes
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from coach import dexdata as DX
from coach import manual as MA
from coach import showdown as SD
from coach import transcript as TR

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB = os.path.join(HERE, "web")
SHARED = os.path.join(ROOT, "train", "dash", "web")
MAX_BODY = 8 << 20


class App:
    def __init__(self, ckpt: str | None, battles: str, belief: str = "full", preload: bool = True):
        self.store = TR.Store(battles)
        self.ckpt, self.belief = ckpt, belief
        self.analyzer = None
        self.error = None
        self.lock = threading.Lock()
        self.loading = False
        if ckpt and preload:
            threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        with self.lock:
            if self.analyzer is not None or not self.ckpt:
                return
            self.loading = True
            try:
                from coach.analysis import Analyzer
                self.analyzer = Analyzer(self.ckpt, belief=self.belief, cache_dir=os.path.join(ROOT, ".jax_cache"))
            except Exception as e:                      # noqa: BLE001  (reported to the page)
                self.error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            finally:
                self.loading = False

    def info(self):
        a = self.analyzer
        return dict(ckpt=self.ckpt, ready=a is not None, loading=self.loading, error=self.error,
                    agent=a.describe() if a else None, belief=self.belief, timings=a.timings[-5:] if a else [])

    # ------------------------------------------------------------------ battles
    def battle_payload(self, t):
        decs = TR.decisions(t)
        model = t.get("manual") or MA.parse(t)
        if not t.get("manual"):
            model["actions_from_choices"] = True
        return dict(transcript=t, decisions=decs, model=model, warnings=t.get("warnings") or [],
                    analysed=os.path.exists(self.store.analysis_path(t["id"])))

    def analyse(self, bid):
        if self.analyzer is None:
            self._load()
        if self.analyzer is None:
            raise RuntimeError(self.error or "no checkpoint (start with --ckpt)")
        t = self.store.load(bid)
        p = self.store.analysis_path(bid)
        prev = json.load(open(p)) if os.path.exists(p) else None
        with self.lock:
            res = self.analyzer.run(t, prev)
        res["transcript_updated"] = t.get("updated")
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, p)
        return res


def manual_new(app: App, req: dict) -> dict:
    sets, warns = DX.parse_paste(req.get("paste", ""))
    if len(sets) != 6:
        raise ValueError(f"paste six Pokemon ({len(sets)} parsed)")
    opp = [DX.to_id(x) for x in req.get("opp_species") or []]
    if len(opp) != 6 or not all(DX.species(x) for x in opp):
        raise ValueError("pick the opponent's six species")
    side = req.get("side") or "p1"
    fmt = req.get("format") or "bo1"
    opp_sheet = None
    if fmt == "bo3" and req.get("opp_paste"):
        opp_sheet, w2 = DX.parse_paste(req["opp_paste"])
        warns += [f"opponent sheet: {w}" for w in w2]
    brought = [int(x) for x in req.get("brought") or []]
    leads = [int(x) for x in req.get("leads") or brought[:2]]
    if len(brought) != 4 or len(set(brought)) != 4 or not set(leads) <= set(brought) or len(leads) != 2:
        raise ValueError("pick your four brought Pokemon and two leads among them")
    brought = leads + sorted(x for x in brought if x not in leads)
    opp_leads = [int(x) for x in req.get("opp_leads") or []]
    if len(opp_leads) != 2:
        raise ValueError("pick the opponent's two leads")
    t = TR.new(source="manual", format=fmt, side=side, players=req.get("players") or ["me", "opponent"], team=sets,
               brought=brought, opp_species=opp, opp_sheet=opp_sheet, hp_exact=True,
               title=req.get("title") or "manual battle")
    own_slots = [f"{side}a", f"{side}b"]
    o = "p2" if side == "p1" else "p1"
    start = []
    for k, i in enumerate(leads):
        st = sets[i]
        start.append({"t": "switch", "slot": own_slots[k], "name": st["name"], "details": MA._own_details(st),
                      "hp": {"hp": 100}, "tags": []})
    for k, i in enumerate(opp_leads):
        start.append({"t": "switch", "slot": f"{o}{'ab'[k]}", "name": DX.base_species(opp[i]),
                      "details": MA._opp_details(t, i), "hp": {"hp": 100}, "tags": []})
    start.sort(key=lambda e: e["slot"])
    # own leads' switch-in abilities (Intimidate, weather / terrain), faster mon first; the opponent's are unknown
    # until seen (add them as extra lines in turn 1, or edit the start lines)
    foes = [f"{o}a", f"{o}b"]
    for k in sorted(range(2), key=lambda k: -DX.calc_stats(sets[leads[k]]["species"], sets[leads[k]]["evs"],
                                                             sets[leads[k]]["nature"])[1]["spe"]):
        start += MA.entry_events(own_slots[k], sets[leads[k]].get("ability", ""), foes)
    model = {"header": None, "start": start, "turns": [], "end": {"winner": ""},
             "preview": {"order": brought}}
    t = MA.apply(t, model)
    t["warnings"] = warns + t["warnings"] + DX.validate_sets(sets)
    return app.store.save(t)


def manual_board(t, model, turn: int) -> dict:
    """State of the battle before turn `turn` (1-based): actives, HP, status, fainted, revealed moves / items."""
    m = dict(model)
    m["turns"] = [dict(x) for x in (model.get("turns") or [])[: max(0, turn - 1)]]
    m["end"] = {"winner": ""}
    st = MA._State(t)
    lines = []
    for ev in m.get("start") or []:
        lines += MA._ev_lines(st, ev)
    for tn in m["turns"]:
        for ev in tn.get("events") or []:
            lines += MA._ev_lines(st, ev)
        for ev in tn.get("replace") or []:
            lines += MA._ev_lines(st, ev)
    revealed = {}
    items, abilities = {}, {}
    hp = {}
    field = {"weather": "", "terrain": "", "trickroom": False}
    boosts, conds = {}, {"p1": [], "p2": []}
    for ln in lines:
        p = ln.split("|")[1:]
        if not p:
            continue
        nm = p[1].split(": ", 1)[1] if len(p) > 1 and ": " in p[1] else ""
        key = f"{p[1][:2]}:{nm}" if nm else ""
        if p[0] == "move" and nm and not any(x.startswith("[from]") for x in p[3:]):
            revealed.setdefault(key, [])
            mid = DX.to_id(p[2])
            if mid not in revealed[key]:
                revealed[key].append(mid)
        elif p[0] in ("-damage", "-heal", "-sethp", "switch", "drag"):
            c = p[3] if p[0] in ("switch", "drag") else p[2]
            h = MA._parse_hp(c)
            hp[key] = h
            if p[0] in ("switch", "drag"):          # boosts leave with the mon that switched out
                for k in [k for k in boosts if k.startswith(p[1][:3] + "|")]:
                    del boosts[k]
                boosts[f"{p[1][:3]}|{key}"] = {}
        elif p[0] in ("-boost", "-unboost") and key:
            b = boosts.setdefault(f"{p[1][:3]}|{key}", {})
            b[p[2]] = max(-6, min(6, b.get(p[2], 0) + (1 if p[0] == "-boost" else -1) * int(p[3])))
        elif p[0] in ("-sidestart", "-sideend") and len(p) > 2:
            c = DX.to_id(p[2].split(":")[-1])
            lst = conds[p[1][:2]]
            if p[0] == "-sidestart" and c not in lst:
                lst.append(c)
            elif p[0] == "-sideend" and c in lst:
                lst.remove(c)
        elif p[0] in ("-item", "-enditem") and key:
            items[key] = ("" if p[0] == "-enditem" else DX.to_id(p[2]))
        elif p[0] == "-ability" and key:
            abilities[key] = DX.to_id(p[2])
        elif p[0] == "-weather":
            if "[upkeep]" not in p:
                field["weather"] = "" if p[1] == "none" else DX.to_id(p[1])
        elif p[0] == "-fieldstart":
            e = DX.to_id(p[1].split(":")[-1])
            if e == "trickroom":
                field["trickroom"] = True
            elif "terrain" in e:
                field["terrain"] = e
        elif p[0] == "-fieldend":
            e = DX.to_id(p[1].split(":")[-1])
            if e == "trickroom":
                field["trickroom"] = False
            elif e == field["terrain"]:
                field["terrain"] = ""
    sides = {}
    for s, side in enumerate(("p1", "p2")):
        mons = []
        for name, mon in st.mons[s].items():
            key = f"{side}:{name}"
            slot = next((k for k, v in st.slots.items() if v is mon and k.startswith(side)), None)
            mons.append(dict(name=name, species=DX.to_id(mon.details.split(",")[0]), details=mon.details, slot=slot,
                             fainted=mon.fainted, status=mon.status, hp=hp.get(key, {"hp": 100}),
                             maxhp=mon.maxhp or None, moves=revealed.get(key, []), item=items.get(key),
                             ability=abilities.get(key),
                             boosts={k: v for k, v in boosts.get(f"{slot}|{key}", {}).items() if v} if slot else {}))
        sides[side] = mons
    field["side_conditions"] = conds
    return dict(sides=sides, field=field, warnings=st.warnings)


class Handler(BaseHTTPRequestHandler):
    app: App = None
    server_version = "coach"

    def log_message(self, fmt, *args):          # quiet
        pass

    def _send(self, body: bytes, ctype: str, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(json.dumps(obj, allow_nan=False, default=str).encode(), "application/json", code)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("request too large")
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw or b"{}")

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        a = self.app
        try:
            if u.path == "/api/info":
                return self._json(a.info())
            if u.path == "/api/dex":
                return self._json(DX.client_dex())
            if u.path == "/api/battles":
                return self._json(a.store.list())
            if u.path == "/api/battle":
                return self._json(a.battle_payload(a.store.load(q.get("id", ""))))
            if u.path == "/api/analysis":
                p = a.store.analysis_path(q.get("id", ""))
                if not os.path.exists(p):
                    return self._json({"error": "not analysed yet"}, 404)
                return self._send(open(p, "rb").read(), "application/json")
            return self._static(u.path)
        except FileNotFoundError:
            return self._json({"error": "not found"}, 404)
        except Exception as e:                      # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}"}, 400)

    def do_POST(self):
        u = urlparse(self.path)
        a = self.app
        try:
            req = self._body()
            if u.path == "/api/battle":
                t = a.store.load(req["id"]) if req.get("id") and os.path.exists(a.store._path(req["id"])) else TR.new()
                for k in ("title", "team", "brought", "opp_species", "opp_sheet", "format", "side", "players", "lines",
                          "choices", "notes", "hp_exact", "opp_genders"):
                    if k in req:
                        t[k] = req[k]
                if "lines" in req:
                    if t.get("manual"):
                        t["manual"] = dict(MA.parse(t), preview=(t["manual"] or {}).get("preview"))
                    if "choices" not in req:
                        keep = t.get("choices") or {}
                        t["choices"] = {**TR.infer_choices(t), **{k: v for k, v in keep.items() if k.endswith(":move")
                                                                  and v and all(c.get("kind") != "unknown" for c in v)}}
                return self._json(a.battle_payload(a.store.save(t)))
            if u.path == "/api/battle/delete":
                a.store.delete(req["id"])
                return self._json({"ok": True})
            if u.path == "/api/team/parse":
                sets, warns = DX.parse_paste(req.get("paste", ""))
                return self._json(dict(sets=sets, warnings=warns, errors=DX.validate_sets(sets),
                                       paste=DX.export_paste(sets) if sets else ""))
            if u.path == "/api/import/showdown":
                sets, warns = DX.parse_paste(req.get("paste", ""))
                if len(sets) != 6:
                    raise ValueError(f"paste your six Pokemon ({len(sets)} parsed)")
                text, ref = req.get("text") or "", ""
                if req.get("url"):
                    text, ref = SD.fetch(req["url"]), SD.replay_id(req["url"])
                t = SD.build(text, sets, me=req.get("me"), side=req.get("side") or None, source_ref=ref or "")
                t["warnings"] = warns
                return self._json(a.battle_payload(a.store.save(t)))
            if u.path == "/api/manual/new":
                return self._json(a.battle_payload(manual_new(a, req)))
            if u.path == "/api/manual/apply":
                t = a.store.load(req["id"])
                t = MA.apply(t, req["model"])
                return self._json(a.battle_payload(a.store.save(t)))
            if u.path == "/api/manual/board":
                t = a.store.load(req["id"])
                return self._json(manual_board(t, req.get("model") or t.get("manual") or MA.parse(t), int(req.get("turn", 1))))
            if u.path == "/api/analyse":
                t0 = time.time()
                res = a.analyse(req["id"])
                res["wall"] = round(time.time() - t0, 3)
                return self._json(res)
            return self._json({"error": "not found"}, 404)
        except FileNotFoundError:
            return self._json({"error": "not found"}, 404)
        except Exception as e:                      # noqa: BLE001
            traceback.print_exc()
            return self._json({"error": f"{type(e).__name__}: {e}"}, 400)

    def _static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        if path.startswith("/shared/"):
            base, rel = SHARED, path[len("/shared/"):]
        elif path.startswith("/assets/"):
            base, rel = os.path.join(SHARED, "assets"), path[len("/assets/"):]
        else:
            base, rel = WEB, path.lstrip("/")
        full = os.path.realpath(os.path.join(base, rel))
        if not full.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(full):
            return self._json({"error": "not found"}, 404)
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if full.endswith(".js"):
            ctype = "text/javascript"
        self._send(open(full, "rb").read(), ctype)


def serve(ckpt, port=8770, host="127.0.0.1", battles=None, belief="full", preload=True):
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("coach binds the loopback interface only")
    app = App(ckpt, battles or os.path.join(HERE, "battles"), belief=belief, preload=preload)
    Handler.app = app
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"coach: http://{host}:{port}/  (checkpoint {ckpt or 'none'}, battles {app.store.root})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return httpd
