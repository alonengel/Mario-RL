"""Offline check of a 9.weight / 9.bias edit on the recorded states of a call (no game playing):
offline.py CALL NEW.npz [REF.npz]   -- how often would the chosen action differ, by situation.
Only valid when 7.weight / 7.bias are the same as in the network that made the trace, unless --recompute."""
import sys
import numpy as np
from lib import load_call, load_w, episodes, ACT, stacks, feats, head

np.set_printoptions(precision=2, suppress=True, linewidth=220)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
call, new = int(args[0]), load_w(args[1])
tr, res = load_call(call)
x = tr["x_before"].astype(int)
a = tr["action"]
q0 = tr["q"].astype(np.float64)
h0 = tr["hidden"].astype(np.float64)
if "--recompute" in sys.argv:
    idx, st = stacks(tr)
    f = feats(new, st)
    q1, h1 = head({k: v.astype(np.float64) for k, v in new.items() if k[0] in "79"}, f.astype(np.float64))
    x, a, q0, h0 = x[idx], a[idx], q0[idx], h0[idx]
    ep = tr["episode"][idx]
else:
    q1 = h0 @ new["9.weight"].astype(np.float64).T + new["9.bias"].astype(np.float64)
    ep = tr["episode"]
n = len(x)
dx = np.zeros(n, int)
dx[:-1] = np.where(ep[1:] == ep[:-1], x[1:] - x[:-1], 0)
nact = (h0 > 0).sum(1)
b0, b1 = q0.argmax(1), q1.argmax(1)
groups = {
    "all": np.ones(n, bool),
    "dense (>=30 active)": nact >= 30,
    "middle (17..29 active)": (nact > 16) & (nact < 30),
    "sparse (<=16 active)": nact <= 16,
    "sparse & dx==0": (nact <= 16) & (dx == 0),
    "x<400": x < 400,
}
for name, m in groups.items():
    ch = (b0 != b1) & m
    print(f"\n== {name}: n={m.sum()}, argmax changed in {ch.sum()} ({100 * ch.sum() / max(1, m.sum()):.1f}%)")
    print("   old argmax:", {ACT[i]: int((b0[m] == i).sum()) for i in range(12) if (b0[m] == i).sum()})
    print("   new argmax:", {ACT[i]: int((b1[m] == i).sum()) for i in range(12) if (b1[m] == i).sum()})
    if ch.sum():
        pairs = {}
        for o, nw in zip(b0[ch], b1[ch]):
            pairs[(ACT[o], ACT[nw])] = pairs.get((ACT[o], ACT[nw]), 0) + 1
        top = sorted(pairs.items(), key=lambda kv: -kv[1])[:8]
        print("   main changes:", ", ".join(f"{o}->{nw}: {c}" for (o, nw), c in top))
