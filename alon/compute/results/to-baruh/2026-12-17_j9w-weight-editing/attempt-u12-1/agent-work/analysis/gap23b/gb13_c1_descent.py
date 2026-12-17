"""Which edits decide the gap-descent decisions? For every gap-descent row (gb07 GD) and gap touchdown row (TD) of calls
0-5, the step-4 greedy action and whether removing one of the earlier edits flips its A status:
  C1 (unit 0 = relu(pre153 - 12) -> R+A+B +0.35), T1 (unit 7 -> R+A +0.35), E1 (0.20*h367 on R+A),
  T4 (unit 10 -> R+B 10), P2 (unit 4 -> -2 Left), N1 (unit 12 -> -3 Left), G1R (units 5/6), P1 (0.6*h122 on A).
Also the unit-0 activation (C1) and its contribution at the descent presses. Writes out_gb13_c1_descent.txt.
Usage: python work/analysis/gap23b/gb13_c1_descent.py"""
import numpy as np
from gblib import load, HERE, CALLS, cache, HA, HL, SHORT, W4

w = W4()
W9 = w["9.weight"].astype(np.float64)
b9 = w["9.bias"].astype(np.float64)
S = dict(np.load(HERE / "sets_gb.npz"))
lines = []
EDITS = {"C1": [0], "T1": [7], "T4": [10], "P2": [4], "N1": [12], "G1R": [5, 6], "T2": [1], "T3": [2]}
for call in CALLS:
    res, tr, z = load(call)
    c = cache(call)
    rows = c["rows"]
    h = np.maximum(c["pre"].astype(np.float64), 0)
    q = h @ W9.T + b9
    g = q.argmax(1)
    sel = np.flatnonzero(S[f"c{call}_GD"] | S[f"c{call}_TD"])
    flips = {}
    for nm, us in EDITS.items():
        qq = q.copy()
        for u in us:
            qq -= h[:, u:u + 1] * W9[:, u][None, :]
        gg = qq.argmax(1)
        flips[nm] = sel[HA[gg[sel]] != HA[g[sel]]]
    qq = q.copy()
    qq[:, 2] -= 0.20 * h[:, 367]
    flips["E1"] = sel[HA[qq[sel].argmax(1)] != HA[g[sel]]]
    qq = q.copy()
    qq[:, 5] -= 0.6 * h[:, 122]
    flips["P1"] = sel[HA[qq[sel].argmax(1)] != HA[g[sel]]]
    ft = z["mario_row_bottom"][rows]
    x = tr["x_before"][rows]
    ep, st = tr["episode"][rows], tr["step"][rows]
    gdA = sel[HA[g[sel]] & S[f"c{call}_GD"][sel]]
    lines.append(f"call {call}: GD+TD rows {len(sel)}; step-4 holds A in {len(gdA)} GD rows; unit 0 (C1) active in "
                 f"{(h[sel, 0] > 0).sum()} GD/TD rows (max {h[sel, 0].max():.2f}); A status decided by: " +
                 ", ".join(f"{k} {len(v)}" for k, v in flips.items()))
    for nm, v in flips.items():
        for k in v:
            lines.append(f"    {nm}: e{ep[k]} s{st[k]} x{x[k]} ft{ft[k]} {'GD rel' + str(S[f'c{call}_rel'][k]) if S[f'c{call}_GD'][k] else 'TD'} "
                         f"step4 {SHORT[g[k]]} (h0 {h[k, 0]:.2f}, h7 {h[k, 7]:.2f}, h367 {h[k, 367]:.2f})")
txt = "\n".join(lines)
print(txt)
(HERE / "out_gb13_c1_descent.txt").write_text(txt + "\n", encoding="utf-8")
