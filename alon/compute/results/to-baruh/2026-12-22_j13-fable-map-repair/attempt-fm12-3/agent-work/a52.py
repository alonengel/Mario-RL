"""Longest static runs in a trace: map, Q values, new-unit activations.  usage: a52.py CALL [n]"""
import sys
import numpy as np
from common import *
call = int(sys.argv[1]); nshow = int(sys.argv[2]) if len(sys.argv) > 2 else 6
t, r = load_trace(call)
ep = t["episode"]; pic = t["picture"]; a = t["action"]; n = len(a)
runs = []; i = 0
while i < n:
    j = i
    while j + 1 < n and ep[j + 1] == ep[i] and (pic[j + 1] == pic[i]).all():
        j += 1
    if j - i + 1 >= 5:
        runs.append((i, j))
    i = j + 1
seen = set()
for i, j in sorted(runs, key=lambda q: q[0] - q[1]):
    key = pic[i].tobytes()
    if key in seen: continue
    seen.add(key)
    m = (i + j) // 2
    q = t["q"][m]; o = np.argsort(-q)[:5]
    acts = np.bincount(a[i:j + 1], minlength=12)
    print(f"\nep {ep[i]} steps {t['step'][i]}..{t['step'][j]} x {t['x_before'][m]} | actions " + " ".join(f"{ACT[k]}:{v}" for k, v in enumerate(acts) if v)
          + f" | u0 {t['hidden'][m, 0]:.2f} u1 {t['hidden'][m, 1]:.2f}")
    print("   top Q: " + ", ".join(f"{ACT[k]} {q[k]:.2f}" for k in o))
    print(show(pic[m]))
    if len(seen) >= nshow: break
