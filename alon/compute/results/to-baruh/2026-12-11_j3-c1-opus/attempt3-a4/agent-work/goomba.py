"""Rough goomba locator for analysis: very dark pixels on the ground line (rows 71-72) right of Mario.
Returns the leftmost column (>= c0) of such pixels, or -1."""
import numpy as np

def goomba_cols(pic, c0=40, c1=84):
    p = pic.astype(np.int16)
    dark = (p[71, c0:c1] < 75) | (p[72, c0:c1] < 75)
    cols = np.flatnonzero(dark) + c0
    return cols

def nearest_goomba(pic, c0=40):
    c = goomba_cols(pic, c0)
    return int(c[0]) if c.size else -1

if __name__ == "__main__":
    import sys
    t = np.load("<packet>/log/calls/000/trace.npz")
    e, lo, hi = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    m = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))
    print(" ".join(f"{t['x_before'][i]}:{t['action'][i]}:{goomba_cols(t['picture'][i]).tolist()}" for i in m))
