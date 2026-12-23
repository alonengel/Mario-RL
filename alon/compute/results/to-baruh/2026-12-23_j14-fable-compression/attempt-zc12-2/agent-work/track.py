"""Track Mario through every recorded game of a call with the hand rule of mario_loc.py.

Saves work/track_NNN.npz with, per trace row: row (face row, -1 if not found), col.
Only used to label recorded pictures for statistics.
"""
import sys

import numpy as np

sys.path.insert(0, "work")
from mario_loc import candidates
from util import load_trace


def track_call(call):
    t = load_trace(call)
    ep, pic, xb = t["episode"], t["picture"], t["x_before"]
    rows = np.full(len(ep), -1)
    cols = np.full(len(ep), -1)
    for e in np.unique(ep):
        idx = np.flatnonzero(ep == e)
        prev = None
        for k, i in enumerate(idx):
            cand = candidates(pic[i], r1=71)
            if prev is None:
                guess_c = min((xb[i] + 8) / 3.05, 40.0)
                # the first frame: nearest column to the guess, not on the enemy row
                cand2 = [c for c in cand if abs(c[1] - guess_c) <= 6]
                if cand2:
                    best = min(cand2, key=lambda c: abs(c[1] - guess_c))
                    prev = (best[0], best[1], k)
                    rows[i], cols[i] = best[0], best[1]
                continue
            gap = k - prev[2]
            cand2 = [c for c in cand if abs(c[1] - prev[1]) <= 2 + gap and abs(c[0] - prev[0]) <= 8 * gap + 2]
            if cand2:
                best = min(cand2, key=lambda c: abs(c[1] - prev[1]) * 3 + abs(c[0] - prev[0]))
                prev = (best[0], best[1], k)
                rows[i], cols[i] = best[0], best[1]
    np.savez(f"work/track_{call:03d}.npz", row=rows, col=cols)
    return rows, cols


if __name__ == "__main__":
    call = int(sys.argv[1])
    rows, cols = track_call(call)
    print("found fraction", (rows >= 0).mean())
    t = load_trace(call)
    for e in (0, 12):
        idx = np.flatnonzero(t["episode"] == e)
        print("episode", e)
        print(" rows", rows[idx].tolist())
        print(" cols", cols[idx].tolist())
