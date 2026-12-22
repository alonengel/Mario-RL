"""Show what a rule reference (refN.decide) would answer on the recorded maps of an episode stretch
(an intent check of the rules on recorded maps; the game is not replayed).
    python work/replay_ref.py CALL REF EPISODE STEP_FROM STEP_TO
"""
import importlib
import sys
import numpy as np
sys.path.insert(0, "work")
ACT = ["--", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]
t = np.load(f"log/calls/{int(sys.argv[1]):03d}/trace.npz")
ref = importlib.import_module(sys.argv[2])
e, s0, s1 = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
idx = np.flatnonzero(t["episode"] == e)
for n, i in enumerate(idx):
    s = int(t["step"][i])
    if s < s0 or s > s1 or n < 3:
        continue
    maps = t["picture"][idx[n - 3:n + 1]]
    a, why = ref.decide(maps)
    f = ref.feet(maps[3])
    print(f"s{s:4d} x{int(t['x_before'][i]):5d} feet{f} recorded {ACT[int(t['action'][i])]:4s}{'*' if t['random'][i] else ' '} new rules: {ACT[a]:4s} {why}")
