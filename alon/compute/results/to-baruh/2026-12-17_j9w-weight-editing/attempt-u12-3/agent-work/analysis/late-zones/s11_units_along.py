"""Selected unit activations along episode stretches (exact hidden). usage:
python s11_units_along.py U1,U2,... CALL:EP:POS0:POS1 [CALL:EP:POS0:POS1 ...]"""
import sys

import numpy as np

from lz_common import HERE, ROOT, HAS_A, SHORT, exact_hidden, load_trace, ep_rows

units = [int(u) for u in sys.argv[1].split(",")]
cache = {}
for spec in sys.argv[2:]:
    c, e, p0, p1 = map(int, spec.split(":"))
    if c not in cache:
        t, _ = load_trace(c)
        if c == 0:
            z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
            rows, h, q = z["rows"], z["h"], z["q"]
            ph = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
            y = np.load(ROOT / "work/analysis/jump-phase/loc.npz")["y"]
        else:
            rows, h, q = exact_hidden(1)
            L = np.load(HERE / "loc_001.npz")
            ph, y = L["phase"], L["y"]
        cache[c] = (t, {r: j for j, r in enumerate(rows)}, h, q, ph, y)
    t, pos_of, h, q, ph, y = cache[c]
    rr = ep_rows(t, e)
    if p0 < 0:
        p0 += len(rr)
    p1 = min(p1, len(rr) - 1)
    print(f"\n# call {c} ep {e} pos {p0}-{p1}")
    print(" pos    x ph  y act    H  Qmax  RAB-RB |" + "".join(f"  u{u:<4d}" for u in units))
    for p in range(p0, p1 + 1):
        r = rr[p]
        if r not in pos_of:
            continue
        j = pos_of[r]
        held = p > 0 and HAS_A[t["action"][rr[p - 1]]]
        qq = q[j]
        print(f"{p:4d} {t['x_before'][r]:4d} {'GUDA?'[int(ph[r])]} {y[r]:3.0f} {SHORT[t['action'][r]]:4s}{'*' if t['random'][r] else ' '}"
              f"{'H' if held else '.'} {qq.max():6.1f} {qq[4] - qq[3]:6.2f} |" + "".join(f" {h[j, u]:6.1f}" for u in units))
