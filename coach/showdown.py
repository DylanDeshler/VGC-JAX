"""Route A: a Pokemon Showdown replay -> transcript.

Input is a replay URL (fetched only when the user gives one: replay.pokemonshowdown.com, generic User-Agent, nothing
personal sent, size-capped; the download is treated as data and only parsed as protocol text) or pasted log text
(the replay page's "download" log, or the battle log). The user's side is chosen by player name (or given); the
user's pasted team supplies what a replay never shows (SPs, nature, the unrevealed moves / item).

Replays are spectator logs: both sides' HP are public percentages (hp_exact False; the request synthesiser estimates
own HP), chat and timer lines are dropped, |showteam| lines (open team sheets, Bo3) give the opponent's sheet.
"""
from __future__ import annotations

import json
import re
import urllib.request

from coach import dexdata as DX
from coach import transcript as TR

HOSTS = ("replay.pokemonshowdown.com",)
MAX_BYTES = 4 << 20
UA = {"User-Agent": "vgc-coach-replay-import"}
DROP = ("|c|", "|c:|", "|j|", "|J|", "|l|", "|L|", "|n|", "|N|", "|raw|", "|html|", "|uhtml", "|uhtmlchange", "|t:|",
        "|inactive", "|inactiveoff", "|chat|", "|chatmsg", "|join|", "|leave|", "|name|", "|timestamp|", "|badge|",
        "|bigerror|", "|error|", "|message|", "|-message|", "|-hint|", "|seed|", "|title|", "|init|", "|rated",
        "|zbroken", "|debug|", "|sentchoice", "|unlink|", "|notify|", "|controlshtml", "|fieldhtml", "|tempnotify")


def replay_id(url: str) -> str | None:
    m = re.match(r"^https?://([^/]+)/([A-Za-z0-9-]+?)(?:-[a-z0-9]{20,}pw)?(?:\.(?:log|json))?/?(?:\?.*)?$", url.strip())
    if not m or m.group(1) not in HOSTS:
        return None
    return url.strip().split("/")[3].split("?")[0].removesuffix(".log").removesuffix(".json")


def fetch(url: str, timeout: float = 15.0) -> str:
    """The replay's protocol log (from <id>.json's `log`), fetched only for an explicit replay URL."""
    rid = replay_id(url)
    if rid is None:
        raise ValueError("only https://replay.pokemonshowdown.com/<id> replay URLs are accepted")
    req = urllib.request.Request(f"https://replay.pokemonshowdown.com/{rid}.json", headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:            # noqa: S310 (fixed host)
        raw = r.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("replay too large")
    data = json.loads(raw.decode("utf-8", "replace"))
    log = data.get("log")
    if not isinstance(log, str):
        raise ValueError("no log in the replay")
    return log


def clean_lines(text: str) -> list[str]:
    out = []
    for ln in (text or "").replace("\r", "").split("\n"):
        ln = ln.rstrip()
        if not ln.startswith("|") or ln == "|" or ln.startswith(DROP):
            continue
        out.append(ln)
    return out


def players(lines) -> list[str]:
    names = ["p1", "p2"]
    for ln in lines:
        p = ln.split("|")
        if len(p) > 3 and p[1] == "player" and p[2] in ("p1", "p2") and p[3]:
            names[0 if p[2] == "p1" else 1] = p[3]
    return names


def build(text: str, team_sets: list[dict], me: str | None = None, side: str | None = None,
          source_ref: str = "") -> dict:
    """Protocol text + the user's sets -> transcript (choices inferred)."""
    lines = clean_lines(text)
    if not any(x.startswith("|poke|") for x in lines) or not any(x.startswith("|start") for x in lines):
        raise ValueError("this does not look like a Showdown battle log (no team preview / start)")
    pl = players(lines)
    if side is None:
        if me and DX.to_id(me) in (DX.to_id(pl[0]), DX.to_id(pl[1])):
            side = "p1" if DX.to_id(me) == DX.to_id(pl[0]) else "p2"
        else:
            raise ValueError(f"which side are you? players: {pl[0]} (p1) / {pl[1]} (p2)")
    opp = "p2" if side == "p1" else "p1"
    pokes = {"p1": [], "p2": []}
    for ln in lines:
        p = ln.split("|")
        if len(p) > 3 and p[1] == "poke":
            pokes[p[2]].append(p[3])
    # the user's sets in team-preview order (the order PS indexes the sheet by)
    team = []
    left = list(team_sets)
    for det in pokes[side]:
        sp = DX.to_id(det.split(",")[0].replace("-*", ""))
        j = next((i for i, st in enumerate(left) if st["species"] == sp or sp.startswith(st["species"])
                  or st["species"].startswith(sp)), None)
        if j is None:
            raise ValueError(f"{det.split(',')[0]} is in the replay's team preview but not in your pasted team")
        team.append(left.pop(j))
    opp_species = [DX.to_id(d.split(",")[0].replace("-*", "")) for d in pokes[opp]]
    opp_genders = [next((x.strip() for x in d.split(",")[1:] if x.strip() in ("M", "F")), "") for d in pokes[opp]]
    opp_sheet = None
    for ln in lines:
        if ln.startswith(f"|showteam|{opp}|"):
            opp_sheet = DX.unpack(ln.split("|", 3)[3])
    tier = next((x.split("|", 2)[2] for x in lines if x.startswith("|tier|")), "")
    fmt = "bo3" if opp_sheet or "bo3" in DX.to_id(tier) else "bo1"
    lines = [x for x in lines if not x.startswith("|showteam|")]
    t = TR.new(source="showdown", source_ref=source_ref, format=fmt, side=side, players=pl, team=team,
               opp_species=opp_species, opp_genders=opp_genders, opp_sheet=opp_sheet, hp_exact=False, lines=lines,
               title=f"{pl[0]} vs {pl[1]}")
    t["brought"] = infer_brought(t)
    t["choices"] = TR.infer_choices(t)
    return t


def infer_brought(t) -> list[int]:
    """Leads in slot order, then the other user mons in order of appearance, then (unseen) the remaining sheet
    indices ascending (a replay never shows a mon that stayed in the back: fix it in the editor)."""
    side = t["side"]
    leads, seen = [None, None], []
    started, turn1 = False, False
    for ln in t["lines"]:
        if ln.startswith("|start"):
            started = True
        if ln.startswith("|turn|"):
            turn1 = True
        p = ln.split("|")
        if started and len(p) > 3 and p[1] in ("switch", "drag") and p[2].startswith(side):
            sp = DX.to_id(p[3].split(",")[0])
            i = next((i for i, st in enumerate(t["team"]) if st["species"] == sp or sp.startswith(st["species"])), None)
            if i is None:
                continue
            if not turn1 and leads["ab".index(p[2][2])] is None:
                leads["ab".index(p[2][2])] = i
            if i not in seen:
                seen.append(i)
    order = [x for x in leads if x is not None]
    order += [i for i in seen if i not in order]
    order += [i for i in range(len(t["team"])) if i not in order]
    return order[:4]
