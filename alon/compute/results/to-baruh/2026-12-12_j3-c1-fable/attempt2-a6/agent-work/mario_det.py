"""Mario height detector on trace pictures. height_rows(p) -> bottom row of the sprite (71 = on ground level), or -1."""
import numpy as np
def mario_bottom(p):
    p = p.astype(np.int32)
    best, br = 0, -1
    for r in range(14, 67):            # top row of a 6-row sprite; bottom = r+5 <= 71
        w = p[r:r+6, 37:45]
        if not (143 <= w.max() <= 178): continue
        if not (w.min() <= 126): continue
        big = p[max(r-1, 0):r+7, 36:46]
        if (big >= 185).any(): continue
        # bright (skin) pixel must sit above dark pixels: skin row within top 4 rows
        s = np.abs(w - 137).sum()
        top = np.abs(p[r-1, 37:45] - 137).sum() if r > 0 else 0
        if top > 25: continue           # sprite top should have clear sky above
        if s > best: best, br = s, r + 5
    return br
if __name__ == "__main__":
    import sys
    t = np.load("log/calls/000/trace.npz")
    ep = t["episode"]; x = t["x_before"]
    for e in (7, 3, 0, 6):
        m = np.flatnonzero((ep == e) & (x >= 890) & (x <= 1200))
        print("ep", e, " ".join(f"{x[i]}:{71 - mario_bottom(t['picture'][i]) if mario_bottom(t['picture'][i])>=0 else '?'}" for i in m))
