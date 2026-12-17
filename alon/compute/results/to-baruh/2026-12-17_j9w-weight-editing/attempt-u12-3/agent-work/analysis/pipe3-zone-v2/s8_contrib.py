"""Per-unit contributions to the gap between the chosen action and the life-saving action at the critical decisions of
the 11 call-001 deaths (exact hidden; call-001 weights = base + step-1 edits). contribution_u = h_u * (W9[c,u] - W9[s,u]);
the bias term is b9[c] - b9[s]. Rows are grouped by error type; for each group the mean gap and the units with the
largest mean contributions are listed (positive = favours the chosen action), plus per-row top-5."""
import numpy as np

from p3c import HERE, NAMES, SHORT, load_trace, weights, exact_hidden

t, _ = load_trace(1)
rows, h, q = exact_hidden(1)
w = weights(1)
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
j_of = {r: j for j, r in enumerate(rows)}
P = np.load(HERE / "lab_001.npz")
L = np.load(HERE / "loc_001.npz")
N = {n: i for i, n in enumerate(SHORT)}
# (ep, pos, life-saving action) ; chosen = recorded argmax
GROUPS = {
    "T1 base landing/settled, A held: RAB vs RB (release)": [(0, 65, "RB"), (0, 66, "RB"), (1, 66, "RB"), (1, 67, "RB"), (13, 64, "RB"), (13, 65, "RB"),
                                                           (19, 67, "RB"), (19, 68, "RB"), (23, 76, "RB"), (23, 77, "RB")],
    "T2 descending into the base (x>=700), A held: RAB vs RB": [(0, 63, "RB"), (0, 64, "RB"), (1, 64, "RB"), (1, 65, "RB"), (13, 61, "RB"), (13, 62, "RB"), (13, 63, "RB"),
                                                              (19, 64, "RB"), (19, 65, "RB"), (19, 66, "RB"), (23, 73, "RB"), (23, 74, "RB"), (23, 75, "RB")],
    "T3 air press / A held while descending toward the ground (open ground): RAB vs RB": [(2, 98, "RB"), (2, 103, "RB"), (17, 75, "RB"), (17, 76, "RB"), (22, 87, "RB"),
                                                                                         (25, 63, "RB"), (14, 63, "RB"), (1, 62, "RB"), (13, 59, "RB"), (23, 71, "RB")],
    "T4 cut at press+1 (noop/RB) vs RAB (hold)": [(1, 61, "RAB"), (13, 58, "RAB"), (23, 70, "RAB"), (17, 69, "RAB")],
    "T5 standing on the pipe-2 top with A released: U/noop vs RA (jump)": [(14, 60, "RA"), (14, 61, "RA")],
    "T6 rising/air: LB release or LA brake vs RAB": [(27, 50, "RAB"), (25, 58, "RAB"), (25, 59, "RAB")],
}
allc = {}
for g, items in GROUPS.items():
    C = []
    print(f"\n=== {g}")
    for e, p, s in items:
        i = np.flatnonzero(t["episode"] == e)[p]
        j = j_of[i]
        hh = h[j].astype(np.float64)
        c = int(np.argmax(q[j]))
        si = N[s]
        contrib = hh * (W9[c] - W9[si])
        gap = q[j][c] - q[j][si]
        C.append(np.r_[contrib, b9[c] - b9[si]])
        top = np.argsort(-np.abs(contrib))[:6]
        off = L["gx"][i][np.isfinite(L["gx"][i])] - t["x_before"][i]
        off = off[(off > -60) & (off < 80)]
        print(f"  ep {e:2d} pos {p:3d} x {t['x_before'][i]:4d} {'GUDA?'[P['phase'][i]]} f{P['f'][i]} goomba {np.round(off).astype(int).tolist()}: "
              f"chosen {SHORT[c]} vs {s}: gap {gap:5.2f} | " + " ".join(f"u{u}:{contrib[u]:+.2f}(h{hh[u]:.0f})" for u in top)
              + f" bias {b9[c] - b9[si]:+.2f}")
    C = np.array(C)
    allc[g] = C
    m = C[:, :512].mean(0)
    top = np.argsort(-np.abs(m))[:10]
    print("  MEAN contributions: " + " ".join(f"u{u}:{m[u]:+.2f}" for u in top) + f" | bias {C[:, 512].mean():+.2f}")
np.savez(HERE / "s8_contrib.npz", **{k[:2]: v for k, v in allc.items()})
