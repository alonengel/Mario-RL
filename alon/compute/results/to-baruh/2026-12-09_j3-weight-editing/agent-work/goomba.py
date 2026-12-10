"""Find Goombas standing on the ground in the recorded pictures (pictures only; no game, no network).

A Goomba on the floor shows, in the 84x84 picture, bright "feet" pixels (>= 165) in row 71, 1-3 columns
wide, with a very dark pixel (<= 70) directly below in row 72, and its dark body above (rows 68-70).
find_goombas(p) -> list of picture columns (centre of the bright run).
"""
import numpy as np


def find_goombas(p):
    p = p.astype(np.int16)
    r71, r72 = p[71], p[72]
    out, c = [], 1
    while c < 83:
        if r71[c] >= 165:
            c1 = c
            while c1 + 1 < 84 and r71[c1 + 1] >= 165:
                c1 += 1
            width = c1 - c + 1
            if width <= 3 and r71[max(c - 2, 0)] < 150 and r71[min(c1 + 2, 83)] < 150:
                if r72[max(c - 1, 0):c1 + 3].min() <= 70 and p[68:70, max(c - 1, 0):c1 + 2].min() <= 125:
                    out.append((c + c1) / 2.0)
            c = c1 + 1
        c += 1
    return out


if __name__ == "__main__":
    import sys

    call, epi, s0, s1 = (int(v) for v in sys.argv[1:5])
    t = np.load(f"log/calls/{call:03d}/trace.npz")
    m = np.flatnonzero((t["episode"] == epi) & (t["step"] >= s0) & (t["step"] < s1))
    for i in m:
        print(f"s{t['step'][i]} x{t['x_before'][i]} {'J' if t['action'][i] else '.'} goombas at columns {find_goombas(t['picture'][i])}")
