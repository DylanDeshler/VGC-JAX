"""Summarise bench/belief_eval.py output: belief vs prior accuracy at decision states, by turn and by what is revealed.

    python bench/belief_report.py reports/belief_eval.npz
"""
import sys

import numpy as np

MOVE, SWITCH = 1, 2


def main(path):
    z = np.load(path)
    T, B = z["turn"].shape
    dec = np.isin(z["phase"], (MOVE, SWITCH)) & ~z["done"].astype(bool)            # [T,B] decision states
    m = np.broadcast_to(dec[:, :, None, None], z["p_item"].shape)                  # [T,B,2,6]
    turn = np.broadcast_to(z["turn"][:, :, None, None], m.shape)
    known = z["known"].astype(np.int32)
    item_k, abil_k = (known & 1) > 0, (known & 2) > 0
    n_mv = sum(((known >> (2 + j)) & 1) for j in range(4))
    seen = known > 0                                                                # any public info on this mon
    f = lambda k: z[k].astype(np.float64)
    print(f"{path}: budget {z['budget'].tolist()}, {B} envs x {T} steps, {dec.sum()} decision states, "
          f"{m.sum() // 1} mon-beliefs")
    print("\ncoverage ceiling (true value in the prior's 16 skeletons): "
          f"item {f('sup_item')[m].mean():.1%}  ability {f('sup_ability')[m].mean():.1%}  "
          f"whole set {f('sup_set')[m].mean():.1%}   off_prior raised {f('off_prior')[m].mean():.1%}   "
          f"overflow {f('overflow')[m].mean():.1%}")

    def row(name, sel):
        if sel.sum() == 0:
            return
        g = lambda k: f(k)[sel].mean()
        print(f"{name:34s} n={sel.sum():7d} | P(true item) {g('p_item0'):.2f}->{g('p_item'):.2f}  "
              f"ability {g('p_ability0'):.2f}->{g('p_ability'):.2f}  moves {g('p_moves0'):.2f}->{g('p_moves'):.2f}  "
              f"set {g('p_set0'):.3f}->{g('p_set'):.3f} | MAP item {g('map_item0'):.0%}->{g('map_item'):.0%}  "
              f"moves {g('map_moves0'):.0%}->{g('map_moves'):.0%} | SP MAE {g('sp_mae0'):.2f}->{g('sp_mae'):.2f}")

    print("\nprior -> posterior, all opponent sheet slots at decision states:")
    row("all", m)
    row("mons with public info", m & seen)
    row("  item still hidden", m & seen & ~item_k)
    row("  ability still hidden", m & seen & ~abil_k)
    row("  <= 2 moves revealed", m & seen & (n_mv <= 2))
    row("  true set inside the prior", m & seen & (f("sup_set") > 0))
    row("  true set outside the prior", m & seen & (f("sup_set") == 0))
    print("\nby turn (mons with public info):")
    for lo, hi in ((1, 1), (2, 3), (4, 6), (7, 10), (11, 99)):
        row(f"  turn {lo}-{hi}", m & seen & (turn >= lo) & (turn <= hi))
    print("\nby team source (all mons):")
    n_bank = int(z["n_bank"])
    src = z["team_ids"][:, :, None, :] // n_bank                                     # [T,B,1,2] per side
    for s, name in enumerate(("meta", "mutated", "generated")):
        # player p's belief is about side 1 - p
        sel = np.stack([src[..., 1], src[..., 0]], 2)[..., None] == s
        row(f"  {name}", m & np.broadcast_to(sel, m.shape))


if __name__ == "__main__":
    main(sys.argv[1])
