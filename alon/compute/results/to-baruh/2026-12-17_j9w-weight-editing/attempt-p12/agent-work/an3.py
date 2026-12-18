import numpy as np, json, sys, os
CALL = os.environ.get("CALL", "000")
t = np.load(f"log/calls/{CALL}/trace.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]
e = int(sys.argv[1]); s0 = int(sys.argv[2]); s1 = int(sys.argv[3])
m = np.flatnonzero((ep == e) & (st >= s0) & (st <= s1))
line = []
for i in m:
    line.append(f"{st[i]}:{x[i]}:{a[i]}{'*' if r[i] else ''}")
print(" ".join(line))
