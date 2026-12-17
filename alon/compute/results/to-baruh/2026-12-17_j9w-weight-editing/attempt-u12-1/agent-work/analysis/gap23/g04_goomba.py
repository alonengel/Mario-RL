"""Track of the gap-2-3 Goomba (the one that bounces between pipe 2 and pipe 3) in every game of calls 0-3.

Per row: the detected ground object (merged fragments, >= 5 px, bottom row >= 69, top row >= 60) whose left edge is in
[628, 745] level x. If several, the largest. Mario's own box is never an object (detector masks it), so the Goomba can be
partly hidden when Mario overlaps it.
Direction: sign of the change of the left edge against the last detection >= 2 decisions earlier (|change| >= 3 px).
Writes work/analysis/gap23/goomba_CALL.npz: row index -> lx, rx, top, npx (NaN where not detected), dir (+1 right,
-1 left, 0 unknown).
Also prints, per game, the Goomba left edge at the first row with Mario x >= 520 (phase check) and the speed.
Usage: python work/analysis/gap23/g04_goomba.py"""
import numpy as np
from g23lib import load, HERE
from g02_dump import merged

for call in (0, 1, 2, 3):
    res, tr, z = load(call)
    o = dict(np.load(HERE / f"objs_{call:03d}.npz"))
    n = len(tr["episode"])
    lx = np.full(n, np.nan)
    rx = np.full(n, np.nan)
    top = np.full(n, np.nan)
    npx = np.zeros(n)
    order = np.argsort(o["row"], kind="stable")
    rows_sorted = o["row"][order]
    starts = np.searchsorted(rows_sorted, np.arange(n))
    ends = np.searchsorted(rows_sorted, np.arange(n), side="right")
    for i in range(n):
        if starts[i] == ends[i]:
            continue
        k = order[starts[i]:ends[i]]
        best = None
        for t in merged(o, k):
            if t[4] >= 5 and t[3] >= 69 and t[2] >= 60 and 628 <= t[5] <= 745:
                if best is None or t[4] > best[4]:
                    best = t
        if best is not None:
            lx[i], rx[i], top[i], npx[i] = best[5], best[6], best[2], best[4]
    d = np.zeros(n, np.int8)
    ep, st = tr["episode"], tr["step"]
    for e in range(30):
        m = np.flatnonzero((ep == e) & ~np.isnan(lx))
        for a in range(len(m)):
            i = m[a]
            for b in range(a - 1, -1, -1):
                j = m[b]
                if st[i] - st[j] >= 2:
                    ch = lx[i] - lx[j]
                    if abs(ch) >= 3 and st[i] - st[j] <= 6:
                        d[i] = 1 if ch > 0 else -1
                    break
    np.savez_compressed(HERE / f"goomba_{call:03d}.npz", lx=lx, rx=rx, top=top, npx=npx, dir=d)
    # phase check
    xb = tr["x_before"]
    line = []
    for e in range(30):
        m = np.flatnonzero(ep == e)
        k = m[xb[m] >= 520]
        if len(k) == 0:
            continue
        i = k[0]
        # nearest detection within +-2 rows of the same episode
        cand = [j for j in range(i - 2, i + 3) if 0 <= j < n and ep[j] == e and not np.isnan(lx[j])]
        if cand:
            j = min(cand, key=lambda j: abs(j - i))
            line.append(f"e{e}:x{xb[i]}/s{st[i]}->G{lx[j]:.0f}{'+' if d[j] > 0 else ('-' if d[j] < 0 else '?')}({st[j]-st[i]:+d})")
        else:
            line.append(f"e{e}:x{xb[i]}/s{st[i]}->G?")
    print(f"call {call}: detected in {np.isfinite(lx).sum()} rows")
    print("  Goomba at Mario's first x>=520: " + " ".join(line))
    # speed: median |change| per decision between consecutive detections of the same episode, 1 decision apart
    sp = []
    for e in range(30):
        m = np.flatnonzero((ep == e) & ~np.isnan(lx))
        for a in range(1, len(m)):
            if st[m[a]] - st[m[a - 1]] == 1:
                sp.append(abs(lx[m[a]] - lx[m[a - 1]]))
    sp = np.array(sp)
    print(f"  per-decision |change| of the left edge: median {np.median(sp):.2f}, mean {sp.mean():.2f}, n {len(sp)}")
