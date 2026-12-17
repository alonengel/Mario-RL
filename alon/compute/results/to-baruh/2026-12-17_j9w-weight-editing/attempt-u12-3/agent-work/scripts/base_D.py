"""D = Q[R+A+B] - Q[R+B] under the step-1 network near tall-pipe faces, by state (call 001 labels).
python base_D.py"""
import numpy as np

from common import ROOT, load_trace, load_weights, run_forward

w = load_weights(ROOT / "work/try1.npz")
t, _ = load_trace(1)
lab = np.load(ROOT / "work/analysis/landing-detector/labels001.npz")
phase = lab["phase"]
rows, q, h = run_forward(w, t)
ph = phase[rows]
x, ep = t["x_before"][rows], t["episode"][rows]
FACES = (594, 722, 898)
d = np.min(np.stack([np.where((f - x >= -2) & (f - x <= 24), f - x, 999) for f in FACES]), 0)
D = q[:, 4] - q[:, 3]
best_other = np.max(np.delete(q, [3, 4], axis=1), axis=1)
lead = np.maximum(q[:, 3], q[:, 4]) - best_other  # how far the better right-twin is above all other actions
# ground-run index at the face
gk = np.full(len(rows), -1)
for i in range(len(rows)):
    if ph[i] == 0 and d[i] <= 6:
        gk[i] = gk[i - 1] + 1 if i > 0 and ep[i - 1] == ep[i] and gk[i - 1] >= 0 else 0
cls = {
    "DOWN near face (d<=24)": (ph == 2) & (d <= 24),
    "UP near face (d<=24)": (ph == 1) & (d <= 24),
    "GROUND at face, 1st row": gk == 0,
    "GROUND at face, rows 2-3": (gk >= 1) & (gk <= 2),
    "GROUND at face, settled (4+)": gk >= 3,
    "GROUND near face d 7-24": (ph == 0) & (d > 6) & (d <= 24),
}
print("class                          n    D p10   p25   p50   p75   p90 | right-twin lead over others p10/p50")
for k, m in cls.items():
    if m.sum():
        p = np.percentile(D[m], [10, 25, 50, 75, 90])
        lp = np.percentile(lead[m], [10, 50])
        print(f"{k:30s} {m.sum():4d} " + " ".join(f"{v:6.2f}" for v in p) + f" | {lp[0]:6.2f} {lp[1]:6.2f}")
