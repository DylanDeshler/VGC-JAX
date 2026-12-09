"""python -m arena <command>: rate (arena/rate.py), match / list (arena/anchors.py), calibrate, server."""
from __future__ import annotations

import sys


def main() -> int:
    cmds = ("rate", "match", "list", "calibrate", "server")
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(f"usage: python -m arena {{{','.join(cmds)}}} ...", file=sys.stderr)
        return 2
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "rate":
        from arena import rate
        return rate.main(rest)
    if cmd in ("match", "list"):
        from arena import anchors
        return anchors.main([cmd] + rest)
    if cmd == "calibrate":
        from arena import calibrate
        return calibrate.main(rest)
    from arena import server
    return server.main(rest)


if __name__ == "__main__":
    sys.exit(main())
