import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t = np.load("log/calls/002/trace.npz")
ep = t["episode"]; x = t["x_before"]; P = t["picture"].astype(np.int32); q = t["q"]; dq = q[:, 1] - q[:, 0]; a = t["action"]; r = t["random"]
icon = P[:, 9, 29]
n = len(x)
stall = np.zeros(n, bool); stall[1:] = (ep[1:] == ep[:-1]) & (x[1:] == x[:-1])
# phase within the 12-decision blink cycle: find index since last transition 120->67 ... simpler: label by (icon, previous icon)
def phase(i):
    # walk back to find start of dark run
    k = 0
    j = i
    while j > 0 and ep[j-1] == ep[i] and not (icon[j] == 67 and icon[j-1] != 67) and k < 14:
        j -= 1; k += 1
    return k if k < 12 else -1
for name, lo, hi in (("pipe1 ~434", 425, 437), ("pipe2 ~594", 585, 597), ("pipe3 ~722", 714, 725), ("pipe4 ~898", 890, 900), ("stairs 2354", 2350, 2358), ("stairs 2402", 2398, 2404)):
    m = np.flatnonzero(stall & (x >= lo) & (x <= hi))
    if m.size == 0: continue
    ph = np.array([phase(i) for i in m])
    row = [dq[m][ph == k].mean() if (ph == k).any() else np.nan for k in range(12)]
    print(f"{name}: n {m.size} dq mean {dq[m].mean():+.2f} std {dq[m].std():.2f} frac>0 {np.mean(dq[m] > 0):.2f} | by blink phase (0,1 = dark): " + " ".join(f"{v:+.1f}" for v in row))
