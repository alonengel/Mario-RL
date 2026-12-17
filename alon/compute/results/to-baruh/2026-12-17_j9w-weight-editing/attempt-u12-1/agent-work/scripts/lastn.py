"""Print the last N decisions of several episodes. Usage: python lastn.py CALL N EP [EP ...]"""
import sys
import numpy as np
from util import load_call, NAMES

call, n = int(sys.argv[1]), int(sys.argv[2])
res, tr = load_call(call)
for e in map(int, sys.argv[3:]):
    m = np.flatnonzero(tr["episode"] == e)
    print(res["episodes"][e])
    for i in m[-n:]:
        q = tr["q"][i]
        order = np.argsort(-q)
        top = " ".join(f"{NAMES[a]}={q[a]:.2f}" for a in order[:4])
        print(f"  step {tr['step'][i]:4d} x {tr['x_before'][i]:4d} act {NAMES[tr['action'][i]]:6s}{'*' if tr['random'][i] else ' '} | {top} | gap {q[order[0]]-q[order[1]]:.3f}")
    print("=====")
