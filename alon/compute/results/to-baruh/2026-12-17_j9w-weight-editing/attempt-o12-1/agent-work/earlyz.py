import numpy as np, sys
sys.path.insert(0, "work")
from common import *

HOLD = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
w = dict(np.load("base.npz"))
Ze, Zo, Zn = [], [], []
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Z = F @ w["7.weight"].T + w["7.bias"]
    Q = np.maximum(Z, 0) @ w["9.weight"].T + w["9.bias"]
    ep, x, a = t["episode"], t["x_before"], t["action"]
    g = Q.argmax(1)
    # states where an A-action is the greedy choice (press or hold), split by region
    aact = ok & HOLD[g] & (Q.max(1) > 15)
    Ze.append(Z[aact & (x >= 110) & (x < 215)])
    Zo.append(Z[aact & (x >= 230)])
    Zn.append(Z[ok & ~HOLD[g] & (x >= 110) & (x < 215)])
Ze, Zo, Zn = np.concatenate(Ze), np.concatenate(Zo), np.concatenate(Zn)
print("A-greedy states early (x 110-215):", len(Ze), " A-greedy states later (x>=230):", len(Zo), " non-A greedy early:", len(Zn))
# separation: early A-states should be high, later A-states low
lo_e = np.percentile(Ze, 10, axis=0)
hi_o = np.percentile(Zo, 95, axis=0)
gap = lo_e - hi_o
for u in np.argsort(-gap)[:12]:
    print(f"u{u:3d} early-A z p10 {lo_e[u]:7.2f} median {np.median(Ze[:, u]):7.2f} | later-A z p95 {hi_o[u]:7.2f} median {np.median(Zo[:, u]):7.2f} | early non-A median {np.median(Zn[:, u]):7.2f}")
