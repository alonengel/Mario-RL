"""Rough vertical position of Mario in each recorded picture (for analysis only).
Once the screen scrolls, Mario stays in picture columns ~38-44. We scan rows 20..71 for the first run of
>=4 consecutive rows that contain a few (1..6) non-sky, non-bright pixels inside that band: the sprite.
Returns the bottom row of that run (ground level is ~71), or -1."""
import numpy as np

def mario_bottom(pic, c0=38, c1=45):
    p = pic.astype(np.int16)[:, c0:c1]
    ns = (np.abs(p - 137) >= 8) & (p < 180)
    cnt = ns.sum(1)
    good = (cnt >= 1) & (cnt <= 6)
    r = 20
    while r < 72:
        if good[r]:
            e = r
            while e + 1 < 72 and good[e + 1]:
                e += 1
            if e - r + 1 >= 4:
                return int(min(e, r + 7))
            r = e + 1
        else:
            r += 1
    return -1

def bottoms(trace):
    return np.array([mario_bottom(pc) for pc in trace["picture"]])

if __name__ == "__main__":
    import sys
    t = np.load("<packet>/log/calls/000/trace.npz")
    e = int(sys.argv[1]); lo, hi = int(sys.argv[2]), int(sys.argv[3])
    m = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))
    print(" ".join(f"{t['x_before'][i]}:{t['action'][i]}:{mario_bottom(t['picture'][i])}" for i in m))
