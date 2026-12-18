import numpy as np, sys, os
call = sys.argv[1]
t = np.load(f"log/calls/{call}/trace.npz"); L = np.load(f"work/loc_{call}.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; q = t["q"].astype(float); a = t["action"]; r = t["random"]
A = [2, 4, 5, 7, 9]; NA = [0, 1, 3, 6, 8, 10, 11]
e, s0, s1 = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
for i in np.flatnonzero((ep == e) & (st >= s0) & (st <= s1)):
    bA = max(A, key=lambda k: q[i, k]); bN = max(NA, key=lambda k: q[i, k])
    kind = "J" if L["js"][i] > L["ws"][i] else "W"; row = L["jrow"][i] if kind == "J" else L["wrow"][i]; sc = max(L["js"][i], L["ws"][i])
    print(f"{st[i]:4d} x{x[i]:5d} a{a[i]:2d}{'*' if r[i] else ' '} maxQ {q[i].max():6.1f}  bestA {bA}  bestNonA {bN}  A-minus-nonA {q[i, bA] - q[i, bN]:6.2f}   Q3-Q4 {q[i,3]-q[i,4]:6.2f}  {kind} row {row:2d} ({sc:.2f})")
