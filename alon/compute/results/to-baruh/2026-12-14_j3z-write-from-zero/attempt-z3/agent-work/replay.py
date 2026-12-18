"""Run a network on the maps recorded in an earlier call and list where its decision differs from the network
that played then (only to check that a designed change does what was meant; nothing is fitted or chosen here).

    python work/replay.py CALL NET.npz [max lines]
"""
import sys
from collections import Counter
import numpy as np
from analyze import load, mario_pos
from netlib import run
from scenes import load as loadnet

t, r = load(sys.argv[1])
w, names = loadnet(sys.argv[2])
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 60
ep, pic, x = t["episode"], t["picture"], t["x_before"]
n = len(ep)
idx = [i for i in range(3, n) if ep[i - 3] == ep[i]]
maps = np.stack([pic[i - 3:i + 1] for i in idx])
q, h = run(w, maps)
new = (q[:, 1] > q[:, 0]).astype(int)
old = (t["q"][idx, 1] > t["q"][idx, 0]).astype(int)
print("decisions compared", len(idx), "different", int((new != old).sum()), " old->new", Counter(zip(old[new != old].tolist(), new[new != old].tolist())))
shown = 0
for k in np.nonzero(new != old)[0]:
    i = idx[k]
    hh = h[k]
    act = " ".join(f"{nm}{hh[j]:.0f}" for j, nm in enumerate(names) if hh[j] > 0)
    if shown < limit:
        print(f"ep {ep[i]:2d} s{t['step'][i]:4d} x{x[i]:5d} mario {str(mario_pos(pic[i])):9s} old {old[k]} new {new[k]}  {act}")
    shown += 1
