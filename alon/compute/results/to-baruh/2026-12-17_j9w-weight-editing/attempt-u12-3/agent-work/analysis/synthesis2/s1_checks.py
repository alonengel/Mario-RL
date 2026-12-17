"""Consistency checks of the shared inputs: try1 == call-001 weights, exact hidden caches agree and reproduce the
recorded Q, call-001 phase labels from three analysts agree. Offline statistics only."""
import numpy as np
from syn2 import ROOT, load, load_weights, W_TRY1

w1 = load_weights(ROOT / "log/calls/001/weights.npz")
base = load_weights(ROOT / "base.npz")
for k in W_TRY1:
    same = np.array_equal(W_TRY1[k], w1[k])
    nd = int((W_TRY1[k] != base[k]).sum())
    print(f"{k:10s} try1==call001 weights: {same}; entries differing from base: {nd}")

for call in (0, 1):
    d = load(call)
    err = np.abs(d["q_ref"] - d["qrec"]).max() if call == 1 else None
    print(f"call {call}: rebuilt rows {len(d['rows'])}; try1 reference Q vs recorded Q max|d| "
          f"{'n/a (call 0 was played with base)' if err is None else f'{err:.2e}'}")
    if call == 0:
        W9 = base["9.weight"].astype(np.float64)
        b9 = base["9.bias"].astype(np.float64)
        qb = d["h"] @ W9.T + b9
        print(f"   base-net Q from exact hidden vs recorded: max|d| {np.abs(qb - d['qrec']).max():.2e}, "
              f"argmax agreement {(qb.argmax(1) == d['qrec'].argmax(1)).mean():.4f}")
    else:
        print(f"   argmax agreement with the record {(d['a_ref'] == d['qrec'].argmax(1)).mean():.4f}; "
              f"recorded non-random actions equal argmax: {(d['a_ref'][~d['rnd']] == d['act'][~d['rnd']]).mean():.4f}")
    print("   regimes (try1 Qmax): " + ", ".join(f"{g} {int((d['reg'] == g).sum())}" for g in ("LOW", "MID", "HIGH")))

# hidden caches of call 001 from three analysts
a = np.load(ROOT / "work/analysis/pipe3-zone-v2/hid_001.npz")
b = np.load(ROOT / "work/analysis/late-zones/hidden_exact_001.npz")
c = np.load(ROOT / "work/analysis/pit1/hid_c1.npz")
print("call-001 hidden caches equal rows:", np.array_equal(a["rows"], b["rows"]), np.array_equal(a["rows"], c["rows"]),
      " max|h| diff pipe3 vs late-zones", float(np.abs(a["h"] - b["h"]).max()), " vs pit1", float(np.abs(a["h"] - c["h"]).max()))

# call-001 phase labels: landing-detector port vs pipe3-zone-v2 vs late-zones
d = load(1)
rows = d["rows"]
L1 = np.load(ROOT / "work/analysis/landing-detector/labels001.npz")["phase"][rows]
L2 = np.load(ROOT / "work/analysis/pipe3-zone-v2/lab_001.npz")["phase"][rows]
L3 = np.load(ROOT / "work/analysis/late-zones/loc_001.npz")["phase"][rows]
print(f"call-001 phase agreement: LD vs pipe3 {(L1 == L2).mean():.3f}, LD vs late-zones {(L1 == L3).mean():.3f}, "
      f"pipe3 vs late-zones {(L2 == L3).mean():.3f}")
for nm, L in (("LD", L1), ("pipe3", L2), ("late", L3)):
    print(f"   {nm:6s} counts G/U/D/apex/unsure: " + " ".join(str(int((L == k).sum())) for k in range(5)))
# physics sanity: fresh ground press -> next row UP
for call in (0, 1):
    d = load(call)
    ep, ph, act = d["ep"], d["ph"], d["act"]
    HAS = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
    nxt_same = np.r_[ep[1:] == ep[:-1], False]
    press = (ph == 0) & HAS[act] & ~d["prevA"] & nxt_same
    up_next = np.r_[ph[1:], 0] == 1
    held_g = (ph == 0) & HAS[act] & d["prevA"] & nxt_same
    print(f"call {call}: fresh ground presses {press.sum()}, next row UP {up_next[press].mean():.3f}; "
          f"A held on ground {held_g.sum()}, next UP {up_next[held_g].mean():.4f}")
