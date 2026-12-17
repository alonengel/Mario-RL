import numpy as np, sys
sys.path.insert(0, "work")
from common import *
def goomba_cols(p):
    """columns of Goomba-like signatures on the ground (bright feet row 70-71 above very dark row 72)."""
    p = p.astype(int)
    cols = []
    for c in range(1, 83):
        if max(p[70, c], p[71, c]) > 165 and min(p[72, max(0, c - 2):c + 3]) < 75:
            cols.append(c)
    # cluster
    out = []
    for c in cols:
        if not out or c - out[-1][-1] > 2: out.append([c])
        else: out[-1].append(c)
    return [int(np.mean(g)) for g in out]
if __name__ == "__main__":
    call = sys.argv[1]; e = int(sys.argv[2]); lo, hi = int(sys.argv[3]), int(sys.argv[4])
    t, r = load_trace(call)
    idx = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= lo) & (t["x_before"] <= hi))
    for i in idx:
        print(t["step"][i], t["x_before"][i], NAMES[t["action"][i]] + ("*" if t["random"][i] else ""), f"{t['q'][i].max():.0f}", goomba_cols(t["picture"][i]))
