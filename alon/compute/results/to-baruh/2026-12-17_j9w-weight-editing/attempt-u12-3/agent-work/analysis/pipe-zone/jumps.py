"""Detect jump starts and wasted A presses in the pipe zone from actions + Mario's estimated top row.

A 'ground press' = decision p whose action holds A, the previous decision did not, and Mario stands at p
(top row >= 65 on flat ground, or top within +-2 of the pipe-top level when x is over a pipe).
An 'air press' = fresh A press while Mario is clearly airborne (top <= 62 away from pipe tops): no jump can start.
For every ground press: x, speed (x[p]-x[p-1]), A-hold length, lowest top row (= apex) within 14 decisions, x at apex,
and whether x passed the next pipe-block position.
Writes jumps.tsv and prints a table.
python work/analysis/pipe-zone/jumps.py [EP ...]"""
import sys

import numpy as np

from pz import HAS_A, HERE, SHORT, load_trace

BLOCKS = [(594, 640, 50), (722, 768, 45), (898, 944, 45)]  # (block x, right edge x, Mario top row when on the pipe)


def support_top(x):
    for xb, xr, lvl in BLOCKS:
        if xb + 3 <= x <= xr:
            return lvl
    return None


def standing(x, top):
    if not np.isfinite(top):
        return None
    if top >= 65:
        return True
    s = support_top(x)
    if s is not None and abs(top - s) <= 2:
        return True
    return False


def main():
    t, res = load_trace(0)
    mp = np.load(HERE / "mario_pos.npz")
    eps = [int(a) for a in sys.argv[1:]] or range(30)
    lines = []
    hdr = "ep\tpos\tx\tspeed\tact\tground\thold\tapex_top\tapex_x\tnext_block\tpassed\tprev_noA_pos"
    print(hdr)
    for e in eps:
        rows = np.flatnonzero(t["episode"] == e)
        x = t["x_before"][rows].astype(int)
        act = t["action"][rows]
        top = mp["top"][rows]
        n = len(rows)
        for p in range(1, n):
            if not (HAS_A[act[p]] and not HAS_A[act[p - 1]]):
                continue
            if not (480 <= x[p] <= 960):
                continue
            st = standing(x[p], top[p])
            hold = 0
            while p + hold < n and HAS_A[act[p + hold]]:
                hold += 1
            win = slice(p, min(n, p + 14))
            tt = top[win]
            if np.isfinite(tt).any():
                k = int(np.nanargmin(tt))
                apex_top, apex_x = float(tt[k]), int(x[p + k])
            else:
                apex_top, apex_x = np.nan, -1
            nb = next((xb for xb, _, _ in BLOCKS if xb >= x[p] - 2), None)
            passed = ""
            if nb is not None:
                fut = x[p:min(n, p + 16)]
                passed = "yes" if (fut > nb + 3).any() else "no"
            lines.append(f"{e}\t{p}\t{x[p]}\t{x[p] - x[p - 1]}\t{SHORT[act[p]]}\t{st}\t{hold}\t{apex_top}\t{apex_x}\t{nb}\t{passed}\t")
            print(lines[-1])
    (HERE / "jumps.tsv").write_text(hdr + "\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
