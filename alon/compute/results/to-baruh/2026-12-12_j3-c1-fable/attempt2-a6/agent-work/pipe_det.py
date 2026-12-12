import numpy as np
def pipe_left(p, lo=20, hi=80):
    """picture column of the left edge of the nearest pipe body at/after column lo (rows 67..70), or -1"""
    p = p.astype(np.int32)
    for c in range(lo, hi):
        ok = True
        for r in (67, 69, 70):
            if not (105 <= p[r, c] <= 135 and p[r, c + 1] >= 135 and p[r, c + 2] >= 165 and p[r, c + 3] >= 180): ok = False; break
        if ok and abs(p[67, c + 2] - p[70, c + 2]) <= 6 and abs(p[67, c + 3] - p[70, c + 3]) <= 6: return c
    return -1
if __name__ == "__main__":
    t = np.load("log/calls/002/trace.npz")
    ep = t["episode"]; x = t["x_before"]; P = t["picture"]
    for e in (1, 9):
        m = np.flatnonzero((ep == e) & (x >= 380) & (x <= 940))
        seen = set(); out = []
        for i in m:
            if x[i] in seen: continue
            seen.add(x[i]); out.append(f"{x[i]}:{pipe_left(P[i], 44)}")
        print("ep", e, " ".join(out))
