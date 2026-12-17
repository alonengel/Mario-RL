"""Label decisions of traces 000-002 into situation groups around pipe faces (pipes 2, 3, 4).
face stretch = consecutive decisions with x within the face window and dx small; k = decisions since arrival.
Saves groups_CCC.npz with: face (0 none / 2 / 3 / 4), k (decisions since arrival, -1 if not at a face),
pre (1 for the last 2 decisions before an arrival), passrise (rising in a run-up jump that passed the pipe without
stopping, x within 60 px before the face), static (scroll in stack == 0)."""
import numpy as np

from common import ME, load_call

FACES = {2: (590, 596), 3: (719, 724), 4: (894, 900)}
for c in (0, 1, 2):
    d = load_call(c, feat=False)
    T = np.load(ME / f"table_{c:03d}.npz")
    ep, x, st = d["episode"], d["x_before"].astype(int), d["step"]
    hgt, scr = T["height"], T["scroll"]
    N = len(x)
    face = np.zeros(N, int)
    k = np.full(N, -1)
    pre = np.zeros(N, int)
    passrise = np.zeros(N, int)
    for e in np.unique(ep):
        rows = np.flatnonzero(ep == e)
        xs = x[rows]
        for f, (lo, hi) in FACES.items():
            j = 0
            while j < len(rows):
                if lo <= xs[j] <= hi and (j == 0 or xs[j - 1] < lo or xs[j - 1] > hi):
                    # arrival at the face window; stretch continues while x stays in [lo-3, hi]
                    j0 = j
                    while j < len(rows) and lo - 3 <= xs[j] <= hi:
                        j += 1
                    if j - j0 >= 2 or (j < len(rows) and xs[j] <= hi):  # stopped at least once
                        for q in range(j0, j):
                            face[rows[q]] = f
                            k[rows[q]] = q - j0
                        for q in (j0 - 1, j0 - 2):
                            if q >= 0:
                                pre[rows[q]] = f
                else:
                    j += 1
            # run-up passes: first crossing beyond hi+4 with no face stretch in the 8 decisions before it
            cross = np.flatnonzero(xs > hi + 4)
            for jc in cross:
                if jc == 0 or xs[jc - 1] > hi + 4:
                    continue
                q0 = max(0, jc - 8)
                if (face[rows[q0:jc]] == f).any():
                    continue
                for q in range(q0, jc + 1):
                    if hi - 60 <= xs[q] <= hi + 16:
                        passrise[rows[q]] = f
    np.savez(ME / f"groups_{c:03d}.npz", face=face, k=k, pre=pre, passrise=passrise)
    for f in (2, 3, 4):
        print(f"call {c} pipe {f}: face states {np.sum(face == f)}, arrivals {np.sum((face == f) & (k == 0))}, "
              f"pass-rise states {np.sum(passrise == f)}")
