"""Display names for engine ids (no JAX): train/dash/web/assets/dex.json written by fetch_assets.py (the Pokemon
Showdown client's names / types / sprite ids for vgcjax/data/ids.py), with a title-case fallback when the file or an
id is missing (the ids are PS ids, so toID(fallback) == id still holds for the protocol)."""
from __future__ import annotations

import json
import os

from vgcjax.data import ids

DEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "assets", "dex.json")
_cache: dict = {"mtime": None, "dex": None, "path": None}


def load(path: str = DEX_PATH) -> dict:
    try:
        mt = os.path.getmtime(path)
    except OSError:
        mt = None
    if _cache["path"] != path or _cache["mtime"] != mt:
        dex = dict(species={}, moves={}, items={}, abilities={})
        if mt is not None:
            try:
                with open(path) as f:
                    dex.update(json.load(f))
            except (OSError, ValueError):
                pass
        _cache.update(mtime=mt, dex=dex, path=path)
    return _cache["dex"]


def version(path: str = DEX_PATH) -> float:
    """Changes when dex.json appears / changes (part of the battle.json cache key)."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0.0


def title(i: str) -> str:
    return str(i)[:1].upper() + str(i)[1:] if i else ""


def species(sid: str) -> str:
    e = load()["species"].get(sid)
    return e[0] if e else title(sid)


def species_types(sid: str) -> list:
    e = load()["species"].get(sid)
    return list(e[1]) if e else []


def sprite_id(sid: str) -> str:
    e = load()["species"].get(sid)
    return e[2] if e else sid


def move(mid: str) -> str:
    e = load()["moves"].get(mid)
    return e[0] if e else title(mid)


def move_info(mid: str) -> dict:
    e = load()["moves"].get(mid)
    return dict(name=e[0], type=e[1], category=e[2], target=e[3]) if e else dict(name=title(mid), type="",
                                                                                   category="", target="")


def item(iid: str) -> str:
    return load()["items"].get(iid) or title(iid)


def ability(aid: str) -> str:
    return load()["abilities"].get(aid) or title(aid)


def effect(eid: str) -> str:
    """An effect id of unknown kind (move / ability / item / condition) -> display name."""
    d = load()
    for tab in ("moves", "abilities", "items"):
        e = d[tab].get(eid)
        if e:
            return e[0] if isinstance(e, list) else e
    return title(eid)


def effect_kind(eid: str) -> str:
    """'item' / 'ability' / 'move' / 'condition' / '' (first match; conditions win: 'psychicterrain' is both)."""
    if eid in ids.CONDITIONS:
        return "condition"
    if eid in ids.ITEMS:
        return "item"
    if eid in ids.ABILITIES:
        return "ability"
    if eid in ids.MOVES:
        return "move"
    return ""
