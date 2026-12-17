"""Print x trajectory and actions of episodes: python xtraj.py CALL EP[,EP..] [--every K] [--from S] [--to T]"""
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
p = argparse.ArgumentParser()
p.add_argument("call", type=int)
p.add_argument("eps")
p.add_argument("--every", type=int, default=1)
p.add_argument("--start", type=int, default=0)
p.add_argument("--end", type=int, default=99999)
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / f"{a.call:03d}" / "trace.npz")
ep, step, x, act, rnd, q = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["q"]
for e in [int(s) for s in a.eps.split(",")]:
    m = np.flatnonzero((ep == e) & (step >= a.start) & (step <= a.end))
    print(f"--- ep {e}")
    line = []
    for k, i in enumerate(m):
        if k % a.every:
            continue
        line.append(f"{step[i]}:{x[i]}:{SHORT[act[i]]}{'*' if rnd[i] else ''}:{q[i].max():.0f}")
        if len(line) == 10:
            print("  " + "  ".join(line))
            line = []
    if line:
        print("  " + "  ".join(line))
