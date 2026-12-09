"""Download the dashboard's third-party frontend assets (untracked, see .gitignore). The dashboard never loads anything
from a CDN at view time: run this once per checkout.

1. train/dash/web/vendor/: code, pinned by version and sha256 (a mismatch deletes the download and fails):
  echarts.min.js  Apache ECharts 5.6.0 (Apache-2.0), dist/echarts.min.js of the npm package (the npm registry tarball
                  and jsDelivr serve byte-identical files)
2. train/dash/web/assets/ (data for the replay viewer; skipped with --no-sprites): display names / types for the
   engine's id space (vgcjax/data/ids.py) and a sprite per species, from the Pokemon Showdown client's public data
   (play.pokemonshowdown.com: data/pokedex.json, moves.json, items.js, abilities.js; sprites/gen5 and gen5-back PNGs,
   the Showdown sprite id `toID(baseSpecies)-toID(forme)`, Mega formes included). Written:
     assets/dex.json           {species: {id: [name, [types], spriteid]}, moves: {id: [name, type, category, target]},
                               items: {id: name}, abilities: {id: name}}; ids missing from the client's data are absent
                               (the viewer title-cases them)
     assets/sprites/{front,back}/<spriteid>.png   (gen5; species without one: the animated .gif, else none)
     assets/sprites.json       {spriteid: [front path | null, back path | null]}
     assets/manifest.json      counts, bytes, missing sprites, fetch time
   Downloads are sequential with a small delay, under a generic User-Agent, and skipped when the file exists. Species
   without a sprite get the viewer's text + type-colour card. Sprites and data are third-party content: never commit
   them.

$ uv run python train/dash/fetch_assets.py           # skips assets already present (vendor: with the right hash)
$ uv run python train/dash/fetch_assets.py --force   # re-download the vendor files
$ uv run python train/dash/fetch_assets.py --no-sprites
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "vendor")
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "assets")
PS_CLIENT = "https://play.pokemonshowdown.com"
UA = {"User-Agent": "dashboard-fetch-assets"}           # generic client name, nothing personal
DELAY_S = 0.1
ASSETS = [
    dict(name="echarts.min.js", url="https://cdn.jsdelivr.net/npm/echarts@5.6.0/dist/echarts.min.js",
         sha256="bf4a223524e40b77c304bec67e1222cf551f14880cf42c69dc046558e11c07b1", licence="Apache-2.0"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(asset, force=False):
    dst = os.path.join(VENDOR, asset["name"])
    if not force and os.path.exists(dst) and sha256(dst) == asset["sha256"]:
        print(f"ok       {asset['name']} (present, sha256 verified)")
        return True
    tmp = dst + ".part"
    req = urllib.request.Request(asset["url"], headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    got = sha256(tmp)
    if got != asset["sha256"]:
        os.remove(tmp)
        print(f"FAILED   {asset['name']}: sha256 {got} != pinned {asset['sha256']}", file=sys.stderr)
        return False
    os.replace(tmp, dst)
    print(f"fetched  {asset['name']} ({os.path.getsize(dst)} bytes, sha256 verified, {asset['licence']})")
    return True


def to_id(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _get(url, timeout=60):
    """Bytes of url, or None on 404."""
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def sprite_id(entry, sid):
    """Showdown sprite id of a pokedex entry (client: toID(baseSpecies) + '-' + toID(forme))."""
    if not entry:
        return sid
    if entry.get("forme") and entry.get("baseSpecies"):
        return f"{to_id(entry['baseSpecies'])}-{to_id(entry['forme'])}"
    return to_id(entry.get("name", sid))


def js_names(src):
    """{id: name} from a client data .js file ('exports.X = {id:{...,name:"...",...},...}'): a brace-depth scan, so the
    entry's own name is taken (not a nested object's)."""
    out, key, depth, i, n = {}, None, 0, 0, len(src)
    start = src.index("{")
    i = start
    while i < n:
        c = src[i]
        if c == '"':                                   # skip strings
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            if depth == 2 and key is not None and key not in out and src[max(0, i - 5):i] == "name:":
                out[key] = src[i + 1:j]
            i = j + 1
            continue
        if c == "{":
            if depth == 1:
                m = re.search(r"([a-z0-9]+)\s*:\s*$", src[max(start, i - 64):i])
                key = m.group(1) if m else None
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 1:
                key = None
        i += 1
    return out


def build_dex(raw):
    """The id space's names / types / sprite ids from the client's data files (raw: {file: bytes})."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from vgcjax.data import ids
    pokedex = json.loads(raw["pokedex.json"])
    moves = json.loads(raw["moves.json"])
    items, abilities = js_names(raw["items.js"].decode()), js_names(raw["abilities.js"].decode())
    dex = dict(species={}, moves={}, items={}, abilities={})
    cosmetic = {}                                      # cosmetic formes ('Florges-Blue') have no entry of their own
    for e in pokedex.values():
        for c in e.get("cosmeticFormes", []) or []:
            base, _, forme = c.partition("-")
            cosmetic[to_id(c)] = [c, e.get("types", []), f"{to_id(base)}-{to_id(forme)}"]
    for sid in ids.SPECIES[1:]:
        e = pokedex.get(sid)
        if e:
            dex["species"][sid] = [e["name"], e.get("types", []), sprite_id(e, sid)]
        elif sid in cosmetic:
            dex["species"][sid] = cosmetic[sid]
    for mid in ids.MOVES[1:]:
        e = moves.get(mid)
        if e:
            dex["moves"][mid] = [e["name"], e.get("type", ""), e.get("category", ""), e.get("target", "")]
    for iid in ids.ITEMS[1:]:
        if iid in items:
            dex["items"][iid] = items[iid]
    for aid in ids.ABILITIES[1:]:
        if aid in abilities:
            dex["abilities"][aid] = abilities[aid]
    return dex


def fetch_sprites(force=False):
    """dex.json + front / back gen5 sprites for every species of the id space (sequential, polite)."""
    t0 = time.time()
    os.makedirs(os.path.join(ASSETS_DIR, "sprites", "front"), exist_ok=True)
    os.makedirs(os.path.join(ASSETS_DIR, "sprites", "back"), exist_ok=True)
    dex_path = os.path.join(ASSETS_DIR, "dex.json")
    if force or not os.path.exists(dex_path):
        raw = {}
        for name in ("pokedex.json", "moves.json", "items.js", "abilities.js"):
            raw[name] = _get(f"{PS_CLIENT}/data/{name}")
            time.sleep(DELAY_S)
        dex = build_dex(raw)
        with open(dex_path + ".part", "w") as f:
            json.dump(dex, f, separators=(",", ":"), sort_keys=True)
        os.replace(dex_path + ".part", dex_path)
        print(f"fetched  assets/dex.json ({len(dex['species'])} species, {len(dex['moves'])} moves, "
              f"{len(dex['items'])} items, {len(dex['abilities'])} abilities)")
    with open(dex_path) as f:
        dex = json.load(f)
    from vgcjax.data import ids
    sprite_ids = sorted({(dex["species"].get(s) or [None, None, s])[2] for s in ids.SPECIES[1:]})
    got = missing = n_new = 0
    miss = []
    index = {}
    # gen5 PNGs (small); species without one (new Champions Megas) fall back to the animated sprites, else none
    sources = dict(front=(("gen5", ".png"), ("ani", ".gif")), back=(("gen5-back", ".png"), ("ani-back", ".gif")))
    for sp in sprite_ids:
        index[sp] = [None, None]
        for vi, view in enumerate(("front", "back")):
            for path, ext in sources[view]:
                rel = f"sprites/{view}/{sp}{ext}"
                dst = os.path.join(ASSETS_DIR, rel)
                if not os.path.exists(dst) and not os.path.exists(dst + ".404"):
                    body = _get(f"{PS_CLIENT}/sprites/{path}/{sp}{ext}", timeout=30)
                    time.sleep(DELAY_S)
                    if body is None:
                        open(dst + ".404", "w").close()        # remembered: not re-requested on the next run
                    else:
                        with open(dst + ".part", "wb") as f:
                            f.write(body)
                        os.replace(dst + ".part", dst)
                        n_new += 1
                if os.path.exists(dst):
                    index[sp][vi] = rel
                    got += 1
                    break
            if index[sp][vi] is None:
                missing += 1
                miss.append(f"{view}/{sp}")
    with open(os.path.join(ASSETS_DIR, "sprites.json"), "w") as f:
        json.dump(index, f, separators=(",", ":"), sort_keys=True)
    size = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(os.path.join(ASSETS_DIR, "sprites"))
               for fn in fns if fn.endswith((".png", ".gif")))
    man = dict(species=len(ids.SPECIES) - 1, sprite_ids=len(sprite_ids), files=got, new=n_new, missing=miss,
               sprite_bytes=size, fetch_seconds=round(time.time() - t0, 1), source=PS_CLIENT, fetched_at=time.time())
    with open(os.path.join(ASSETS_DIR, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(f"sprites  {got} files ({n_new} new, {missing} missing: text cards), {size / 1e6:.2f} MB, "
          f"{man['fetch_seconds']}s -> {ASSETS_DIR}")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="fetch pinned dashboard assets")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--no-sprites", action="store_true", help="skip the replay viewer's dex data + sprites")
    a = ap.parse_args(argv)
    os.makedirs(VENDOR, exist_ok=True)
    ok = all([fetch(x, a.force) for x in ASSETS])
    if not a.no_sprites:
        ok = fetch_sprites(a.force) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
