"""Effect of an edited network on the recorded states of a call (only evaluates one given edit).
python whatif.py CALLDIR FEATS.npz EDITED.npz [list]"""
import sys
from collections import Counter

import numpy as np

S = ["0", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "D", "U"]
d, fpath, wpath = sys.argv[1], sys.argv[2], sys.argv[3]
show = len(sys.argv) > 4
t = np.load(f"{d}/trace.npz")
f = np.load(fpath)
idx, X = f["idx"], f["feats"].astype(np.float32)
w = dict(np.load(wpath))
h = np.maximum(X @ w["7.weight"].T + w["7.bias"], 0)
q = h @ w["9.weight"].T + w["9.bias"]
ep, xb, rnd = t["episode"][idx], t["x_before"][idx], t["random"][idx]
q0 = t["q"][idx]
a0, a1 = q0.argmax(1), q.argmax(1)
n = len(idx)
nxt = np.full(len(t["episode"]), -1)
nxt[:-1] = np.where(t["episode"][1:] == t["episode"][:-1], t["x_before"][1:], -1)
prv = np.full(len(t["episode"]), -1)
prv[1:] = np.where(t["episode"][1:] == t["episode"][:-1], t["x_before"][:-1], -1)
still = (prv[idx] == xb)
moving = (nxt[idx] - xb >= 6)
ch = a0 != a1
print(f"decisions: {n}; greedy action changes: {ch.sum()} ({ch.mean():.1%})")
print(f"  in still states: {(ch & still).sum()} of {still.sum()};  in moving states: {(ch & moving).sum()} of {moving.sum()}")
print("  changes (old->new):", Counter(f"{S[a]}->{S[b]}" for a, b in zip(a0[ch], a1[ch])).most_common(12))
mv = ch & ~still
xs = Counter(int(x) // 50 * 50 for x in xb[mv])
print("  non-still changes by x bucket:", sorted(xs.items()))
print("  new greedy freq (all):", {S[a]: int(c) for a, c in sorted(Counter(a1.tolist()).items())})
if show:
    for i in np.flatnonzero(mv):
        o = np.sort(q0[i])[::-1]
        print(f"FLIP ep {ep[i]} x {xb[i]} step {t['step'][idx[i]]} {S[a0[i]]}->{S[a1[i]]} Qbest {o[0]:.2f} margin0 {q0[i][a0[i]] - q0[i][a1[i]]:.2f} dx {nxt[idx[i]] - xb[i]}")
