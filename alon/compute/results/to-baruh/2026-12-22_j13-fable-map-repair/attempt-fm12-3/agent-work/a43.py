"""Stuck states in a trace: the most frequent identical newest maps, with action counts and the new unit's activation.  usage: a43.py CALL UNIT"""
import sys
import numpy as np
from common import *
call = int(sys.argv[1]); unit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
t, r = load_trace(call)
pics = t["picture"]
keys = {}
for i, p in enumerate(pics):
    keys.setdefault(p.tobytes(), []).append(i)
top = sorted(keys.values(), key=len, reverse=True)[:6]
for idxs in top:
    i = idxs[len(idxs) // 2]
    acts = np.bincount(t["action"][idxs], minlength=12)
    eps = np.unique(t["episode"][idxs])
    q = t["q"][i]; o = np.argsort(-q)[:5]
    print(f"\n{len(idxs)} decisions, episodes {eps}, x {t['x_before'][i]}, unit {unit} act: mean {t['hidden'][idxs, unit].mean():.2f} | actions " + " ".join(f"{ACT[k]}:{v}" for k, v in enumerate(acts) if v))
    print("   top Q: " + ", ".join(f"{ACT[k]} {q[k]:.2f}" for k in o))
    print(show(pics[i]))
