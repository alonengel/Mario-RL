"""Compare greedy decisions of an edited network with the recorded ones, on recorded states (no playing)."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call, path = sys.argv[1], sys.argv[2]
t, r = load_trace(call)
w0 = dict(np.load(f"log/calls/{call}/weights.npz"))
w1 = dict(np.load(path))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q0, H0 = head(w0, F); Q1, H1 = head(w1, F)
a0, a1 = Q0.argmax(1), Q1.argmax(1)
x = t["x_before"]; low = Q0.max(1) < 15
ch = ok & (a0 != a1)
print(f"changed decisions: {ch.sum()} of {ok.sum()} ({ch.sum()/ok.sum():.1%}); in low-Q states {(ch & low).sum()} of {(ok & low).sum()}; in high-Q {(ch & ~low).sum()} of {(ok & ~low).sum()}")
def dist(m, a):
    c = np.bincount(a[m], minlength=12)
    return " ".join(f"{n}={k}" for n, k in zip(NAMES, c) if k)
for lo, hi in [(0, 250), (250, 350), (350, 450), (450, 600), (600, 700), (700, 760), (760, 800), (800, 920), (920, 1100), (1100, 3200)]:
    for nm, sel in (("lowQ", low), ("hiQ", ~low)):
        m = ok & sel & (x >= lo) & (x < hi)
        if m.sum() == 0: continue
        print(f"x {lo:4d}-{hi:4d} {nm:4s} n={m.sum():5d} changed={(m & ch).sum():5d} | old: {dist(m, a0)}")
        print(f"{'':31s} | new: {dist(m, a1)}")
