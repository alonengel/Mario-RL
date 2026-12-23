import sys, numpy as np
sys.path.insert(0, "work")
from util import *
np.set_printoptions(linewidth=250, suppress=True, precision=2)
S, C, DS1, DS2, DS3, X, G = [], [], [], [], [], [], []
for c in (0, 1, 2):
    t = load_trace(c); s = np.load(f"work/s{c:03d}.npy"); ep = t["episode"]; x = t["x_before"].astype(float)
    d = np.zeros((3, len(s)))
    for k in (1, 2, 3):
        same = np.zeros(len(s), bool); same[k:] = ep[k:] == ep[:-k]
        d[k - 1, k:] = np.where(same[k:], x[k:] - x[:-k], np.nan)   # Mario's travel over the last k decisions
        d[k - 1, :k] = np.nan
    S.append(s); C.append(t["hidden"][:, :32].astype(float)); DS1.append(d[0]); DS2.append(d[1]); DS3.append(d[2]); X.append(x); G.append(c * 100 + ep)
S, C, D1, D2, D3, X, G = map(np.concatenate, (S, C, DS1, DS2, DS3, X, G))
static = (D3 == 0)                         # x unchanged over the last 3 decisions: all 4 pictures show the same screen
moving = (D1 >= 9) & (D2 >= 18) & (D3 >= 27)  # full speed during the whole stack
first = (D1 == 0) & (D2 > 0)               # first decision after stopping
second = (D2 == 0) & (D3 > 0)
for name, lo, hi in (("pipe 1 foot", 310, 328), ("pipe 2 foot", 476, 488), ("pipe 3 foot", 592, 612), ("pipe 4 foot", 768, 788)):
    inr = (S >= lo) & (S <= hi)
    ms, mm = inr & static, inr & moving
    if ms.sum() < 3 or mm.sum() < 3:
        print(name, "not enough data", ms.sum(), mm.sum()); continue
    # compare at matched s: for each static sample the moving samples within 3 px
    diffs, dists = [], []
    for i in np.flatnonzero(ms)[::7]:
        j = np.flatnonzero(mm & (np.abs(S - S[i]) <= 3))
        if len(j):
            diffs.append(C[i] - C[j].mean(0)); dists.append(np.linalg.norm(C[i] - C[j], axis=1).min())
    diffs = np.array(diffs)
    md = diffs.mean(0)
    print(f"{name}: static n {ms.sum()} ({len(np.unique(G[ms]))} games) moving n {mm.sum()} ({len(np.unique(G[mm]))} games) | matched pairs {len(diffs)}")
    print(f"   |mean(static - moving at same s)| = {np.linalg.norm(md):.2f}; scatter of that difference (rms distance from its mean) = {np.sqrt(((diffs - md) ** 2).sum(1).mean()):.2f}; nearest moving sample at same s is {np.mean(dists):.2f} away")
    print("   largest components (dim:value):", [(int(k), round(float(md[k]), 2)) for k in np.argsort(-np.abs(md))[:6]])
    # how far is static from the moving samples anywhere within +-40 px?  (could a moving place elsewhere look like standing here?)
    near = []
    for i in np.flatnonzero(ms)[::7]:
        j = np.flatnonzero(moving & (np.abs(S - S[i]) <= 40))
        near.append((np.linalg.norm(C[i] - C[j], axis=1).min(), S[j][np.linalg.norm(C[i] - C[j], axis=1).argmin()] - S[i]))
    near = np.array(near)
    print(f"   nearest moving sample within +-40 px: distance median {np.median(near[:,0]):.2f} min {near[:,0].min():.2f}, at offset median {np.median(near[:,1]):+.0f} px")
    for nm, msk in (("1st decision after stopping", inr & first), ("2nd", inr & second)):
        if msk.sum():
            i = np.flatnonzero(msk)
            dstat = [np.linalg.norm(C[k] - C[ms & (np.abs(S - S[k]) <= 3)].mean(0)) if (ms & (np.abs(S - S[k]) <= 3)).any() else np.nan for k in i]
            print(f"   {nm}: n {len(i)} distance to the static mean at same s: median {np.nanmedian(dstat):.2f}")
