"""Download the dashboard's third-party frontend assets into train/dash/web/vendor/ (untracked, see .gitignore).

The dashboard never loads anything from a CDN at view time: run this once per checkout. Each asset is pinned by
version and sha256; a mismatch deletes the download and fails. Assets:
  echarts.min.js  Apache ECharts 5.6.0 (Apache-2.0), dist/echarts.min.js of the npm package (the npm registry tarball
                  and jsDelivr serve byte-identical files)

$ uv run python train/dash/fetch_assets.py           # skips assets already present with the right hash
$ uv run python train/dash/fetch_assets.py --force
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "vendor")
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
    req = urllib.request.Request(asset["url"], headers={"User-Agent": "dashboard-fetch-assets"})   # generic client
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


def main(argv=None):
    ap = argparse.ArgumentParser(description="fetch pinned dashboard assets")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    a = ap.parse_args(argv)
    os.makedirs(VENDOR, exist_ok=True)
    ok = all([fetch(x, a.force) for x in ASSETS])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
