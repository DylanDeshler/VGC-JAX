"""python -m arena <command>: rate (arena/rate.py), ladder / promote (arena/ladder.py), match / list (arena/anchors.py),
calibrate, server, play (arena/play.py: battle a checkpoint yourself in the browser)."""
from __future__ import annotations

import sys


def main() -> int:
    cmds = ("rate", "ladder", "promote", "match", "list", "calibrate", "server", "play")
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(f"usage: python -m arena {{{','.join(cmds)}}} ...", file=sys.stderr)
        return 2
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "rate":
        from arena import rate
        return rate.main(rest)
    if cmd == "ladder":
        from arena import ladder
        return ladder.main(rest)
    if cmd == "promote":
        from arena import ladder
        return ladder.promote_main(rest)
    if cmd in ("match", "list"):
        from arena import anchors
        return anchors.main([cmd] + rest)
    if cmd == "calibrate":
        from arena import calibrate
        return calibrate.main(rest)
    if cmd == "play":
        from arena import play
        return play.main(rest)
    from arena import server
    return server.main(rest)


if __name__ == "__main__":
    sys.exit(main())
