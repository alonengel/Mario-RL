"""Segment each episode's low-regime rows into stalls (runs of Qmax <= 5, gaps of < 3 non-low rows merged) and describe them.

For each stall: start pos/x, length, composition by sub-situation, action histogram, how it ended.
Also: action histograms per sub-situation, and the A-hold statistics per sub-situation.
"""
import numpy as np

from lr_common import HAS_A, HERE, NAMES, basic, regime

d = basic()
sub = np.load(HERE / "sub.npy", allow_pickle=False)
qmax, x, ep, pos, act, rnd, tte = d["qmax"], d["x"], d["ep"], d["pos"], d["act"], d["rnd"], d["tte"]
low = regime(qmax) == "low"
SUBS = ["pipe", "edge", "retreat-move", "death", "other"]
print("Stalls (runs of low rows; gaps < 3 merged):")
print(" ep  start   x0  len  end-x  maxx-after | pipe edge move death other | top actions | ended")
for e in range(30):
    rows = np.flatnonzero(ep == e)
    lo = rows[low[rows]]
    if len(lo) == 0:
        continue
    runs = []
    s = lo[0]
    prev = lo[0]
    for r in lo[1:]:
        if r - prev > 3:
            runs.append((s, prev))
            s = r
        prev = r
    runs.append((s, prev))
    for s, f in runs:
        seg = np.arange(s, f + 1)
        comp = [int(np.sum(low[seg] & (sub[seg] == k))) for k in SUBS]
        hist = np.bincount(act[seg][~rnd[seg]], minlength=12)
        top = " ".join(f"{NAMES[a]}:{hist[a]}" for a in np.argsort(-hist)[:3] if hist[a])
        after = rows[rows > f]
        if len(after) == 0:
            ended = f"episode end ({d['epend'][f]})"
            mxa = x[f]
        else:
            mxa = x[after].max()
            nx = after[:6]
            ended = "Q recovers: " + " ".join(f"{x[i]}:{NAMES[act[i]]}{'*' if rnd[i] else ''}:{qmax[i]:.0f}" for i in nx[:4])
        print(f" {e:2d} {pos[s]:5d} {x[s]:4d} {len(seg):5d} {x[f]:5d} {mxa:6d}     | " + " ".join(f"{c:4d}" for c in comp)
              + f" | {top} | {ended}")

print("\nPolicy action histogram (non-random rows) per low sub-situation:")
for k in SUBS:
    m = low & (sub == k) & ~rnd
    hist = np.bincount(act[m], minlength=12)
    print(f"  {k:12s} n={m.sum():5d} " + " ".join(f"{NAMES[a]}:{hist[a] / m.sum():.2f}" for a in np.argsort(-hist) if hist[a]))
    hA = HAS_A[act[m]].mean()
    print(f"  {'':12s} fraction of policy decisions holding A: {hA:.2f}")
# fraction of time A is held in consecutive decisions (A held now and in the previous decision)
prevA = np.r_[False, HAS_A[act[:-1]]] & np.r_[False, ep[1:] == ep[:-1]]
for k in SUBS:
    m = low & (sub == k)
    print(f"  {k:12s} P(A held now | A held before) = {np.mean(HAS_A[act[m & prevA]]):.2f};  "
          f"P(A now | no A before) = {np.mean(HAS_A[act[m & ~prevA]]):.2f}")
