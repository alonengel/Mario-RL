import sys, json
import numpy as np
call = sys.argv[1] if len(sys.argv) > 1 else "000"
t = np.load(f"log/calls/{call}/trace.npz")
ep, st, xb, q, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"], t["picture"]
names = ["NOOP","R","R+A","R+B","R+A+B","A","L","L+A","L+B","L+A+B","D","U"]
hasA = np.array([0,0,1,0,1,1,0,1,0,1,0,0], bool)
maxq = q.max(1)
srt = np.sort(q, 1); gap = srt[:, -1] - srt[:, -2]
bins = [-100, 0, 5, 20, 50, 80, 200]
print("maxQ bin: count, median gap, frac greedy-with-A, action histogram (greedy)")
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (maxq >= lo) & (maxq < hi) & ~rnd
    if m.sum() == 0: continue
    h = np.bincount(act[m], minlength=12)
    top = np.argsort(-h)[:5]
    print(f"[{lo:4d},{hi:4d}) n={m.sum():5d} gap~{np.median(gap[m]):5.2f} A%={hasA[act[m]].mean()*100:4.0f} ",
          ", ".join(f"{names[a]}:{h[a]}" for a in top))
# A held across consecutive decisions
prevA = np.r_[False, hasA[act[:-1]]] & np.r_[False, ep[1:] == ep[:-1]]
curA = hasA[act]
print("decisions with A pressed:", curA.sum(), " of which A newly pressed:", (curA & ~prevA).sum())
# frame change in stuck states
d = np.r_[0, np.abs(pic[1:].astype(int) - pic[:-1].astype(int)).mean((1, 2))]
m = (maxq < 5) & np.r_[False, ep[1:] == ep[:-1]]
print("mean abs frame change when maxQ<5: %.3f ; when maxQ>50: %.3f" % (d[m].mean(), d[(maxq > 50)].mean()))
# how much of maxQ<5 time is static frames
print("fraction of maxQ<5 decisions with identical frame to previous:", (d[m] == 0).mean())
