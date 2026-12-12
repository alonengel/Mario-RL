import sys, json
import numpy as np
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz")
ep, xb, act, rnd = t["episode"], t["x_before"], t["action"], t["random"]; d = t["q"][:, 1] - t["q"][:, 0]
for jp, P in ((2, 608), (3, 736), (4, 912)):
    print(f"== pipe {jp}: actions from dx 132 down to arrival (| marks dx 118, 90, 70, 28); R = random; stuck = decisions with x within 3 px of P-14")
    nst = 0; n = 0
    for e in range(30):
        m = np.where((ep == e) & (xb >= P - 132) & (xb <= P - 10))[0]
        if len(m) < 5: continue
        n += 1
        s = ""; marks = [118, 90, 70, 28]; mi = 0
        for i in m:
            dx = P - xb[i]
            while mi < len(marks) and dx <= marks[mi]: s += "|"; mi += 1
            if abs(dx - 14) <= 3: continue
            s += ("r" if act[i] == 0 else "R") if rnd[i] else str(act[i])
        stuck = int((np.abs(xb[m] - (P - 14)) <= 3).sum())
        nst += stuck >= 7
        print(f"  ep {e:2d} {s:40s} stuck {stuck:3d}")
    print(f"  -> stuck (>=7 decisions): {nst} of {n}")
