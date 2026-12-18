"""Locate Mario in the 84x84 pictures (analysis only). Returns per-row (top_row, left_col) or (-1,-1)."""
import sys; sys.path.insert(0,'work')
from lib import *
import numpy as np

H_, W_ = 6, 5
def candidates(p):
    """list of (score, r, c) windows that look like Mario"""
    p = p.astype(np.int32)
    out = []
    for r in range(6, 72 - H_ + 1):
        for c in range(0, 48):
            win = p[r:r+H_, c:c+W_]
            if win.shape != (H_, W_): continue
            if win.max() > 172 or win.min() < 88: continue
            skin = ((win >= 143) & (win <= 168)).sum()
            dark = ((win >= 92) & (win <= 128)).sum()
            sky = (win == 137).sum()
            if skin < 1 or dark < 4: continue
            if sky > 18: continue
            # ring above must be mostly sky-ish or scenery, not required
            out.append((skin * 2 + dark - 0.3 * sky, r, c))
    return out

def track(T, ep):
    rows = np.flatnonzero(T.ep == ep)
    res = np.full((len(rows), 2), -1, int)
    prev = None
    for k, i in enumerate(rows):
        cand = candidates(T.pic[i])
        if not cand: prev = None if prev is None else prev; continue
        if prev is None:
            # prefer left-centre columns 18..42
            cand2 = [(s - 0.5 * abs(c - 34), r, c) for s, r, c in cand]
        else:
            cand2 = [(s - 1.5 * (abs(c - prev[1]) + 0.5 * abs(r - prev[0])), r, c) for s, r, c in cand if abs(c - prev[1]) <= 5 and abs(r - prev[0]) <= 14]
            if not cand2: cand2 = [(s - 0.5 * abs(c - 34), r, c) for s, r, c in cand]
        s, r, c = max(cand2)
        res[k] = (r, c); prev = (r, c)
    return rows, res

if __name__ == "__main__":
    call, ep, s0, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    T = Trace(call)
    rows, res = track(T, ep)
    sel = [k for k in range(len(rows)) if s0 <= T.st[rows[k]] < s0 + n]
    pics = []; labels = []
    for k in sel:
        i = rows[k]; p = T.pic[i][20:84].copy()
        r, c = res[k]
        if r >= 0:
            rr = r - 20
            if 0 <= rr < 64:
                p[max(rr-1,0), max(c-1,0):c+W_+1] = 255
                p[min(rr+H_,63), max(c-1,0):c+W_+1] = 255
        pics.append(p); labels.append(f"{T.st[i]} x{T.x[i]} a{T.a[i]} r{r}")
    out = f"work/my_{call}_{ep}_{s0}.png"
    montage(pics, labels, cols=8, scale=3, path=out)
    print(out); print([tuple(int(v) for v in res[k]) for k in sel])
