"""Release bias delta on the R+A+B/R+B pair, cancelled by rising-leaning units (equal weights k each):
D(RAB-RB) = -delta + k * (h448 + h228 + h273). Release rates by phase on calls 0/1 (labels), HIGH regime A-choices.
python combo_phase.py REF.npz DELTA"""
import sys

import numpy as np

from common import ROOT, load_trace, load_weights, run_forward

HAS_A = np.array([a in (2, 4, 5, 7, 9) for a in range(12)])
ref = load_weights(sys.argv[1])
d = float(sys.argv[2])
UP_UNITS = [448, 228, 273]
base = load_weights(ROOT / "base.npz")
for call, lp in ((0, "work/analysis/jump-phase/labels.npz"), (1, "work/analysis/landing-detector/labels001.npz")):
    t, _ = load_trace(call)
    lab = np.load(ROOT / lp)
    rows, _, h = run_forward(base, t)
    h = h.astype(np.float64)
    ph = lab["phase"][rows]
    ep = t["episode"][rows]
    q0 = h @ ref["9.weight"].T.astype(np.float64) + ref["9.bias"]
    upsum = h[:, UP_UNITS].sum(1)
    hi = q0.max(1) > 20
    asc = np.zeros(len(rows), int)
    for i in range(len(rows)):
        if ph[i] == 1:
            asc[i] = asc[i - 1] + 1 if i > 0 and ep[i - 1] == ep[i] and ph[i - 1] == 1 else 1
    means = {k: upsum[hi & m].mean() for k, m in (("G", ph == 0), ("U", ph == 1), ("D", ph == 2))}
    k = d / means["U"]
    print(f"=== call {call}: mean(h448+h228+h273) in HIGH rows G {means['G']:.1f} U {means['U']:.1f} D {means['D']:.1f}; k = {k:.4f}")
    for name, kk in (("plain bias", 0.0), ("bias + UP-cancel", k)):
        q1 = q0.copy()
        shift = -d + kk * upsum
        q1[:, 4] += shift / 2
        q1[:, 3] -= shift / 2
        a0, a1 = q0.argmax(1), q1.argmax(1)
        out = []
        for pn, m in (("G", ph == 0), ("U1-2", (ph == 1) & (asc <= 2)), ("U3+", (ph == 1) & (asc >= 3)), ("D", ph == 2)):
            s = hi & m & HAS_A[a0]
            out.append(f"{pn} {(~HAS_A[a1[s]]).mean():.3f}")
        print(f"  {name:17s}: released " + "  ".join(out))
