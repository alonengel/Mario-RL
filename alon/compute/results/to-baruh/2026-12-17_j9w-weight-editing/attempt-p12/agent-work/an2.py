import numpy as np, json, sys, os
CALL = os.environ.get("CALL", "000")
t = np.load(f"log/calls/{CALL}/trace.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]
np.set_printoptions(precision=2, suppress=True, linewidth=220)
eps = [int(s) for s in sys.argv[1].split(",")]
n = int(sys.argv[2])
for e in eps:
    m = np.flatnonzero(ep == e)[-n:]
    print("=== ep", e)
    for i in m:
        print(f"{st[i]:4d} x{x[i]:5d} a{a[i]:2d}{'*' if r[i] else ' '} max{q[i].max():6.2f} | ", " ".join(f"{v-q[i].max():6.2f}" for v in q[i]))
