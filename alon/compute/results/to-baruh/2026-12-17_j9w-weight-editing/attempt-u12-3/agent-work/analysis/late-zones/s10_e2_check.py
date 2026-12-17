"""Where does the step-1 entry W9[4,122] -= 0.18 (E2) decide the argmax? For calls 000 and 001 (exact hidden) compare
Q with base W9[4,122] and with the step-1 value. Lists every row whose argmax differs, with A state (previous action
had A), phase, x, both argmaxes and u122. Note: call-001 rows were played with E2, call-000 rows without it."""
import numpy as np

from lz_common import HERE, ROOT, HAS_A, NAMES, exact_hidden, load_trace, load_weights, ep_rows

base = load_weights(ROOT / "base.npz")
try1 = load_weights(ROOT / "log/calls/001/weights.npz")
W0 = base["9.weight"].astype(np.float64)
W0[4, 367] = try1["9.weight"][4, 367]  # keep the u367 part of step 1, remove only E2
W1 = try1["9.weight"].astype(np.float64)
b = base["9.bias"].astype(np.float64)
for call in (0, 1):
    t, _ = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h = z["rows"], z["h"].astype(np.float64)
        ph = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
    else:
        rows, h, _ = exact_hidden(1)
        h = h.astype(np.float64)
        ph = np.load(HERE / "loc_001.npz")["phase"]
    q0 = h @ W0.T + b
    q1 = h @ W1.T + b
    a0, a1 = q0.argmax(1), q1.argmax(1)
    ch = np.flatnonzero(a0 != a1)
    print(f"\n=== call {call}: rows where E2 decides the argmax: {len(ch)} (u122>0 rows: {int((h[:, 122] > 0).sum())})")
    ep = t["episode"]
    for j in ch:
        r = rows[j]
        rr = ep_rows(t, ep[r])
        p = int(np.flatnonzero(rr == r)[0])
        held = p > 0 and HAS_A[t["action"][rr[p - 1]]]
        played = NAMES[t["action"][r]] + ("*" if t["random"][r] else "")
        print(f"  ep {ep[r]:2d} pos {p:4d} x {t['x_before'][r]:4d} {'GUDA?'[int(ph[r])]} A{'held' if held else 'free'} "
              f"u122 {h[j, 122]:5.1f} | without E2: {NAMES[a0[j]]:6s} with E2: {NAMES[a1[j]]:6s} "
              f"(gap {q0[j, a0[j]] - q0[j, a1[j]]:.2f}) Qmax {q1[j].max():6.1f} played {played}")
