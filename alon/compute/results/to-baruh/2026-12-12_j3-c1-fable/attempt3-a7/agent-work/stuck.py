import sys, json
import numpy as np
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
d = q[:,1]-q[:,0]
for e in range(30):
    m = np.where(ep == e)[0]
    x = xb[m]
    # find stretches where x doesn't advance by more than 3 over >= 6 decisions
    i = 0; out = []
    while i < len(m):
        j = i
        while j + 1 < len(m) and abs(x[j+1] - x[i]) <= 4: j += 1
        if j - i >= 6:
            seg = m[i:j+1]
            out.append(f"x{x[i]}: {j-i+1} dec (jumpfrac {act[seg].mean():.2f}, mean d {d[seg].mean():+.1f})")
        i = j + 1
    if out: print(f"ep {e:2d}: " + "; ".join(out))
