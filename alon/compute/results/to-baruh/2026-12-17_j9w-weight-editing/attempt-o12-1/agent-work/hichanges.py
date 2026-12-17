import numpy as np, sys
sys.path.insert(0, "work")
from common import *
wpath = sys.argv[1]; thr = float(sys.argv[2]) if len(sys.argv) > 2 else 15
w = dict(np.load(wpath)); w0 = dict(np.load("base.npz"))
from collections import Counter
for call in ("000", "001"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
    Q, H = head(w, F); Q0, H0 = head(w0, F)
    S = H0[:, [322, 349, 432, 379, 367]].sum(1)
    m = ok & (Q0.max(1) >= thr) & (Q.argmax(1) != Q0.argmax(1))
    c = Counter((NAMES[a], NAMES[b]) for a, b in zip(Q0[m].argmax(1), Q[m].argmax(1)))
    print(call, "changed", m.sum(), dict(c.most_common(12)))
    xs = t["x_before"][m]
    print("   x of changes:", np.histogram(xs, bins=[0, 400, 450, 600, 760, 920, 1100, 3200])[0], " S median", np.median(S[m]).round(1))
