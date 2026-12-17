"""Press+1 rows in the pipe-3 approach (fresh ground press at x 640-700, calls 000 + 001; duplicates of the shared
prefix counted once): cut (argmax at press+1 has no A) vs held. Goomba offset, Q gap (best A-action minus best non-A)
and the units that differ."""
import numpy as np

from p3c import HAS_A, HERE, SHORT, load_trace, exact_hidden

U = [447, 153, 189, 429, 15, 230, 20, 102, 170, 92, 227, 93, 129, 89, 70, 448, 122, 322, 349]
seen = set()
recs = []
for call in (0, 1):
    t, _ = load_trace(call)
    rows, h, q = exact_hidden(call)
    j_of = np.full(len(t["episode"]), -1)
    j_of[rows] = np.arange(len(rows))
    P = np.load(HERE / f"lab_{call:03d}.npz")
    L = np.load(HERE / f"loc_{call:03d}.npz")
    ep, act, x, rnd = t["episode"], t["action"], t["x_before"], t["random"]
    r0 = {e: np.flatnonzero(ep == e)[0] for e in np.unique(ep)}
    for i in range(1, len(ep) - 1):
        if ep[i + 1] != ep[i] or ep[i - 1] != ep[i] or not (640 <= x[i] <= 700):
            continue
        if not HAS_A[act[i]] or HAS_A[act[i - 1]] or P["phase"][i] != 0:
            continue
        k = i + 1
        key = (int(ep[i]), int(i - r0[ep[i]]), int(x[i]))
        if key in seen or j_of[k] < 0:
            continue
        seen.add(key)
        qq = q[j_of[k]]
        a1 = int(np.argmax(qq))
        bestA = qq[HAS_A].max()
        bestN = qq[~HAS_A].max()
        off = L["gx"][k][np.isfinite(L["gx"][k])] - x[k]
        off = off[(off > -40) & (off < 100)]
        o = int(round(off[np.argmin(np.abs(off))])) if len(off) else None
        recs.append((call, key, int(x[k]), SHORT[act[k]] + ("*" if rnd[k] else ""), SHORT[a1], bestA - bestN, o, h[j_of[k]]))
print("call ep pos  x(k+1) act(k+1) argmax  bestA-bestNonA  goomba |  " + " ".join(f"{u:>5d}" for u in U))
for c, key, xx, a, am, gap, o, hh in sorted(recs, key=lambda r: r[5]):
    print(f"c{c} e{key[0]:2d} p{key[1]:3d} x{xx:4d} {a:>5s} {am:>4s} {gap:+6.2f} {str(o):>5s} | " + " ".join(f"{hh[u]:5.1f}" for u in U))
