"""Time series of chosen conv features inside stalls: python work/stuck3.py CALL "ch,r,c ch,r,c ..." [maxlen] [ep x]"""
import sys
import numpy as np
call = sys.argv[1]
feats = [tuple(int(v) for v in s.split(",")) for s in sys.argv[2].split()]
maxlen = int(sys.argv[3]) if len(sys.argv) > 3 else 26
only = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else None
t = np.load(f"log/calls/{call}/trace.npz")
Fz = np.load(f"work/feat_{call}.npz")
P = np.load(f"work/pos_{call}.npz")
F4 = Fz["feat"].reshape(-1, 64, 7, 7)
ep, xb, q, act, rnd, st = t["episode"], t["x_before"], t["q"], t["action"], t["random"], t["step"]
dq = q[:, 1] - q[:, 0]
n = len(ep)
i = 0
while i < n:
    j = i
    while j + 1 < n and ep[j + 1] == ep[i] and xb[j + 1] == xb[i]:
        j += 1
    if j - i + 1 >= 12 and (only is None or (ep[i], xb[i]) == only):
        sel = np.arange(i, min(j + 1, i + maxlen))
        print(f"ep {ep[i]} x {xb[i]} len {j - i + 1} mario col {int(np.median(P['col'][sel]))} row {int(np.median(P['row'][sel]))}")
        print("   step%12: " + " ".join(f"{s % 12:4d}" for s in st[sel]))
        print("   act    : " + " ".join(f"{a:4d}" for a in act[sel]))
        print("   dq     : " + " ".join(f"{v:4.1f}" for v in dq[sel]))
        for (ch, r, c) in feats:
            print(f"   ch{ch}[{r},{c}]".ljust(11) + ": " + " ".join(f"{float(v):4.1f}" for v in F4[sel, ch, r, c]))
    i = j + 1
