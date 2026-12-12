import numpy as np

def _minmax(p, rad):
    H, W = p.shape
    pad = np.pad(p, rad, mode="edge")
    mn = np.full_like(p, 255); mx = np.zeros_like(p)
    for dy in range(2*rad+1):
        for dx in range(2*rad+1):
            s = pad[dy:dy+H, dx:dx+W]
            mn = np.minimum(mn, s); mx = np.maximum(mx, s)
    return mn, mx

def mario_rc(p, c0=33, c1=53, r0=10, r1=63):
    """(row, col) of Mario's body (topmost Mario-like pixel cluster) above ground level, or (-1,-1)."""
    p = p.astype(int)
    mn, mx = _minmax(p, 2)
    cand = (p >= 94) & (p <= 123) & (mn >= 92) & (mx <= 170)
    sub = cand[r0:r1, c0:c1]
    # need at least 3 candidate pixels within a 3x4 patch
    best = (-1, -1)
    rows = np.where(sub.any(1))[0]
    for r in rows:
        cols = np.where(sub[r])[0]
        for c in cols:
            n = sub[r:r+3, max(c-2,0):c+3].sum()
            if n >= 4:
                return int(r + r0), int(c + c0)
    return best

def mario_row(p):
    return mario_rc(p)[0]
