"""python -m coach serve --ckpt run:<dir>[@u] [--port 8770] [--battles DIR] [--belief full|reveals]
python -m coach analyse <battle.json> --ckpt run:<dir>[@u]      (prints the summary; writes <battle>.analysis.json)
python -m coach import-showdown <url-or-log-file> --paste team.txt --me <player name> [--out DIR]

Run JAX-loading commands (serve, analyse) under the memory guard:
    MEM_CAP_GB=8 bash scripts/memguard.sh uv run python -m coach serve --ckpt run:...
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="coach")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--ckpt", default=None)
    s.add_argument("--port", type=int, default=8770)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--battles", default=None)
    s.add_argument("--belief", default="full", choices=["full", "reveals"])
    s.add_argument("--no-preload", action="store_true")
    a = sub.add_parser("analyse")
    a.add_argument("battle")
    a.add_argument("--ckpt", required=True)
    a.add_argument("--belief", default="full", choices=["full", "reveals"])
    i = sub.add_parser("import-showdown")
    i.add_argument("src")
    i.add_argument("--paste", required=True)
    i.add_argument("--me", default=None)
    i.add_argument("--side", default=None)
    i.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "battles"))
    args = ap.parse_args(argv)
    if args.cmd == "serve":
        from coach.server import serve
        serve(args.ckpt, port=args.port, host=args.host, battles=args.battles, belief=args.belief,
              preload=not args.no_preload)
    elif args.cmd == "analyse":
        from coach.analysis import Analyzer
        t = json.load(open(args.battle))
        an = Analyzer(args.ckpt, belief=args.belief)
        res = an.run(t)
        out = args.battle[:-5] + ".analysis.json" if args.battle.endswith(".json") else args.battle + ".analysis.json"
        json.dump(res, open(out, "w"))
        print(json.dumps(dict(summary=res["summary"], timings=res["timings"]), indent=1))
    elif args.cmd == "import-showdown":
        from coach import dexdata as DX
        from coach import showdown as SD
        from coach import transcript as TR
        sets, warns = DX.parse_paste(open(args.paste).read())
        if args.src.startswith("http"):
            text, ref = SD.fetch(args.src), SD.replay_id(args.src)
        else:
            text, ref = open(args.src).read(), os.path.basename(args.src)
        t = SD.build(text, sets, me=args.me, side=args.side, source_ref=ref or "")
        TR.Store(args.out).save(t)
        print(f"saved {t['id']}: {t['title']} ({len(TR.decisions(t))} decisions)", file=sys.stderr)


if __name__ == "__main__":
    main()
