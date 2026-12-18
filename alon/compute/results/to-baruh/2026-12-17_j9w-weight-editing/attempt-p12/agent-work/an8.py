import numpy as np, sys
call = sys.argv[4] if len(sys.argv) > 4 else "000"
t = np.load(f"log/calls/{call}/trace.npz"); L = np.load(f"work/loc_{call}.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; a = t["action"]; r = t["random"]; q = t["q"]
e, s0, s1 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
m = np.flatnonzero((ep == e) & (st >= s0) & (st <= s1))
for i in m:
    kind = "J" if L["js"][i] > L["ws"][i] else "W"
    row = L["jrow"][i] if kind == "J" else L["wrow"][i]
    sc = max(L["js"][i], L["ws"][i])
    print(f"{st[i]:4d} x{x[i]:5d} a{a[i]:2d}{'*' if r[i] else ' '} {kind} row {row:2d} s {sc:.2f} (j {L['js'][i]:.2f} r{L['jrow'][i]:2d} | w {L['ws'][i]:.2f} r{L['wrow'][i]:2d}) maxQ {q[i].max():6.1f} " + "#" * int(max(0, 72 - row)))
