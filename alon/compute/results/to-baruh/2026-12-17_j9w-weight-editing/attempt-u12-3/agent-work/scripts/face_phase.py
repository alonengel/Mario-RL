"""Near tall-pipe faces: unit activations by jump phase, to test an AND-gate 'u367 on and running units still on'.
python face_phase.py"""
import numpy as np

from common import ROOT, load_trace

RUN = [471, 267, 313, 280, 102, 170, 79, 480, 179, 92, 234, 248, 310, 389, 166, 132, 305, 427, 162]
SHOW = [367, 349, 463, 153]
FACES = (594, 722, 898)
PH = {0: "GROUND", 1: "UP", 2: "DOWN"}
for call, lab_path in ((0, "work/analysis/jump-phase/labels.npz"), (1, "work/analysis/landing-detector/labels001.npz")):
    t, _ = load_trace(call)
    lab = np.load(ROOT / lab_path)
    phase = lab["phase"]
    h = t["hidden"].astype(np.float32)
    x, qmax, ep = t["x_before"], t["q"].max(1), t["episode"]
    d = np.min(np.stack([np.where((f - x >= 0) & (f - x <= 24), f - x, 999) for f in FACES]), 0)
    near = d <= 24
    run = h[:, RUN].sum(1)
    # how did Mario get here: previous 3 rows' phases
    print(f"=== call {call}: rows within 24 px left of a tall-pipe face")
    print("  phase   n   Qmax med | " + " ".join(f"u{u}" for u in SHOW) + " | runsum p10/p50/p90 | frac(u367>4 & run>40)")
    for k in (0, 1, 2):
        m = near & (phase == k)
        if not m.any():
            continue
        both = (h[m, 367] > 4) & (run[m] > 40)
        print(f"  {PH[k]:6s} {m.sum():5d} {np.median(qmax[m]):6.1f} | " + " ".join(f"{h[m, u].mean():5.1f}" for u in SHOW)
              + f" | {np.percentile(run[m], 10):5.0f} {np.percentile(run[m], 50):5.0f} {np.percentile(run[m], 90):5.0f} | {both.mean():.2f}")
    # UP rows split by whether the previous rows were GROUND at the face (base jump) or not (running jump)
    up = np.flatnonzero(near & (phase == 1))
    base_jump = np.array([any(phase[r - j] == 0 and d[r - j] <= 6 for j in range(1, 6) if r - j >= 0 and ep[r - j] == ep[r]) for r in up])
    for name, sel in (("UP from base", up[base_jump]), ("UP running", up[~base_jump])):
        if len(sel):
            both = (h[sel, 367] > 4) & (run[sel] > 40)
            print(f"  {name:13s} n={len(sel):4d} u367 {h[sel, 367].mean():5.1f} runsum med {np.median(run[sel]):5.0f} frac(both) {both.mean():.2f}")
    dn = np.flatnonzero(near & (phase == 2))
    if len(dn):
        for lo, hi in ((0, 1.0), (1.0, 4), (4, 99)):
            s = dn[(h[dn, 367] > lo) & (h[dn, 367] <= hi)] if lo > 0 else dn[h[dn, 367] <= hi]
            print(f"  DOWN with u367 in ({lo},{hi}]: {len(s)} rows, runsum med {np.median(run[s]) if len(s) else 0:5.0f}")
