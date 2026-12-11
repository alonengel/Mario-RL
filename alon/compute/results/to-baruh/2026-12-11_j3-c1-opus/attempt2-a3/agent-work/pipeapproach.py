"""For each episode and pipe: the last takeoff before reaching the pipe, its distance (pipe_left-16-x), how many
decisions A was held, and whether Mario then got stuck at the pipe base (x unchanged >= 3 decisions)."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
import sys
LAST = "--last" in sys.argv
pipes = {448: 32, 608: 48, 736: 64, 912: 64}
rows = []
for call in (0, 1, 2):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")); p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    ep, x, a, r = t["episode"], t["x_before"], t["action"], t["random"]
    h = np.where(p["bottom"] >= 0, 72 - p["bottom"], 99)
    for e in np.unique(ep):
        idx = np.flatnonzero(ep == e)
        for pl, H in pipes.items():
            before = idx[(x[idx] < pl - 16 + 2)]
            after = idx[x[idx] >= pl + 8]
            if len(before) == 0 or len(after) == 0:
                continue
            seg = idx[(idx >= before[0]) & (idx <= after[0])]
            # stuck?
            xs = x[seg]
            stuck = 0
            for k in range(len(seg)):
                if xs[k] >= pl - 30 and xs[k] <= pl - 14:
                    stuck = max(stuck, int(np.sum(xs == xs[k])))
            # takeoffs (A pressed after release) before the pipe within 120 px
            tk = [i for i in seg if a[i] == 1 and a[i - 1] == 0 and pl - 16 - x[i] <= 120 and pl - 16 - x[i] >= -2]
            if not tk:
                continue
            # the first takeoff in the approach window and how long A held
            i0 = tk[-1] if LAST else tk[0]
            n = 0
            while i0 + n < len(a) and ep[i0 + n] == e and a[i0 + n] == 1:
                n += 1
            rows.append((call, e, pl, pl - 16 - x[i0], n, stuck, bool(r[i0])))
rows = np.array(rows, dtype=object)
for pl in pipes:
    rr = [r_ for r_ in rows if r_[2] == pl]
    print(f"pipe {pl} (h {pipes[pl]} px): first takeoff distance -> held decisions -> stuck length")
    for c, e, _, dist, n, st, rnd in sorted(rr, key=lambda z: z[3]):
        print(f"   d={dist:4d} held={n:2d} stuck={st:3d}{' (random takeoff)' if rnd else ''}  [call {c} ep {e}]")
