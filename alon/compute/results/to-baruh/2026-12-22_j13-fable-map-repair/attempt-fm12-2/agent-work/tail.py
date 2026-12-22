"""Show the last K decisions of an episode: python work/tail.py CALL EP [K] [SKIP_FROM_END]"""
import sys

import numpy as np

from lib import ACT, load, show_many

np.set_printoptions(linewidth=220, precision=2, suppress=True)
call, e = sys.argv[1], int(sys.argv[2])
K = int(sys.argv[3]) if len(sys.argv) > 3 else 12
skip = int(sys.argv[4]) if len(sys.argv) > 4 else 0
res, t = load(call)
m = np.flatnonzero(t["episode"] == e)
end = len(m) - skip
sel = m[max(0, end - K):end]
per = 6
for i in range(0, len(sel), per):
    idx = sel[i:i + per]
    labels = [f"s{t['step'][j]} x{t['x_before'][j]}" for j in idx]
    print(show_many(t["picture"][idx], labels))
    print("  ".join(f"{(ACT[t['action'][j]] + ('*' if t['random'][j] else '')):<16s}" for j in idx))
    for j in idx:
        q = t["q"][j]
        order = np.argsort(-q)
        print(f"   s{t['step'][j]} q: " + " ".join(f"{ACT[o]}={q[o]:.2f}" for o in order[:5]) + f" ... min {ACT[order[-1]]}={q[order[-1]]:.2f}")
    print()
