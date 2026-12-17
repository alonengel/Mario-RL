"""Pipe-4 zone rows (x 860-905) in calls 000 and 001: screen position, phase, key unit activations, Q gaps.
Compares ep 15 (call 001; retreat) with ep 21 (call 001; R+A+B held) and the call-000 pipe-4 base rows."""
import numpy as np

from lz_common import HERE, ROOT, HAS_A, SHORT, exact_hidden, load_trace, ep_rows

U = [349, 367, 322, 432, 379, 463, 137, 244, 335, 26, 93, 189, 122]
for call in (1, 0):
    t, _ = load_trace(call)
    rows, h, q = exact_hidden(call) if call == 1 else (None, None, None)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h, q = z["rows"], z["h"], z["q"]
        loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
        ph = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
        m = loc["m"]
    else:
        L = np.load(HERE / "loc_001.npz")
        ph, m = L["phase"], L["m"]
    pos_of = {r: j for j, r in enumerate(rows)}
    x = t["x_before"]
    sel = [r for r in np.flatnonzero((x >= 860) & (x <= 905)) if r in pos_of]
    print(f"\n##### call {call}: {len(sel)} rows with x 860-905")
    print(" ep  pos    x   m ph act   H   Qmax  RAB-max |" + "".join(f" u{u:<4d}" for u in U))
    eps = np.unique(t["episode"][sel])
    for e in eps:
        rr = ep_rows(t, e)
        first = {r: p for p, r in enumerate(rr)}
        se = [r for r in sel if t["episode"][r] == e]
        if call == 0 and len(se) > 40:
            se = se[:25] + se[-5:]
        for r in se:
            j = pos_of[r]
            p = first[r]
            held = p > 0 and HAS_A[t["action"][rr[p - 1]]]
            qq = q[j]
            print(f"{e:3d} {p:4d} {x[r]:4d} {m[r]:3.0f} {'GUDA?'[int(ph[r])]}  {SHORT[t['action'][r]]:4s}{'*' if t['random'][r] else ' '}"
                  f"{'H' if held else '.'} {qq.max():6.1f} {qq[4] - qq.max():7.2f} |" + "".join(f" {h[j, u]:5.1f}" for u in U))
