import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from collections import Counter
call = sys.argv[1]
t, r = load_trace(call)
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
w0 = dict(np.load("base.npz"))
Q0, H0 = head(w0, F)
S = H0[:, [322, 349, 432, 379, 367]].sum(1)
x = t["x_before"]
zone = ok & (x >= 600) & (x < 715) & (Q0.max(1) >= 15)
print("zone states (600-715, Q>=15):", zone.sum(), " S median", np.median(S[zone]).round(1), " pct90", np.percentile(S[zone], 90).round(1))
for wp in sys.argv[2:]:
    Q1, _ = head(dict(np.load(wp)), F)
    m = zone & (Q1.argmax(1) != Q0.argmax(1))
    c = Counter((NAMES[a], NAMES[b]) for a, b in zip(Q0[m].argmax(1), Q1[m].argmax(1)))
    print(f"  {wp}: changed {m.sum()} -> {dict(c.most_common(10))}")
