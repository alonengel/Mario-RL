"""Offline check of an edited head on the recorded baseline states (no game is played)."""
import numpy as np, sys
sys.path.insert(0, "work")
from feat import head
t = np.load("log/calls/000/trace.npz"); base = dict(np.load("base.npz"))
X = np.load("work/X_000.npy"); valid = np.load("work/valid_000.npy")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; a = t["action"]
dx3 = np.zeros(len(x)); maxx = np.zeros(len(x))
for e in np.unique(ep):
    m = np.flatnonzero(ep == e); dx3[m[3:]] = x[m[3:]] - x[m[:-3]]; maxx[m] = np.maximum.accumulate(x[m])
still = valid & (np.abs(dx3) <= 2)
CATS = {
 "start(x<60)": still & (x < 60) & (maxx < 120),
 "wall434": still & (np.abs(x - 434) <= 1), "wall594": still & (np.abs(x - 594) <= 1),
 "wall722": still & (np.abs(x - 722) <= 1), "wall898": still & (np.abs(x - 897) <= 2),
 "leftedge": still & (maxx - x >= 100),
 "slow(2<dx3<15)": valid & (dx3 > 2) & (dx3 < 15), "mid(15..30)": valid & (dx3 >= 15) & (dx3 < 30), "fast(>=30)": valid & (dx3 >= 30),
 "backward(dx3<-2)": valid & (dx3 < -2),
}
def report(w, label):
    q0, h0, _ = head(base, X); q1, h1, _ = head(w, X)
    a0, a1 = q0.argmax(1), q1.argmax(1)
    print(f"== {label}")
    print(f"{'category':18s} {'n':>5s} {'changed':>8s}  new action histogram (0..11)                          margin of new best over 2nd (p10/p50)")
    for k, m in CATS.items():
        if m.sum() == 0: continue
        s = np.sort(q1[m], 1); mar = s[:, -1] - s[:, -2]
        print(f"{k:18s} {m.sum():5d} {np.mean(a0[m] != a1[m]):8.2f}  {np.bincount(a1[m], minlength=12)}   {np.percentile(mar, 10):5.2f} {np.percentile(mar, 50):5.2f}")
    return q1
if __name__ == "__main__":
    w = dict(np.load(sys.argv[1]))
    report(w, sys.argv[1])
