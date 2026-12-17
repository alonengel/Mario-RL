"""How every game that reached x >= 1140 went through the brick zone (x 1140-1300) and the pit-2 approach
(x 1300-1440) in calls 000 and 001: per decision x, action, A-held, phase (G/U/D) and feet row.
Compact format: x:act[H]:phase:feet."""
import numpy as np

from lz_common import HERE, ROOT, HAS_A, SHORT, load_trace, ep_rows

for call in (0, 1):
    t, res = load_trace(call)
    if call == 0:
        L = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
        ph = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
        y = L["y"]
    else:
        L = np.load(HERE / "loc_001.npz")
        ph, y = L["phase"], L["y"]
    for er in res["episodes"]:
        e = er["episode"]
        if er["max_x"] < 1140:
            continue
        rr = ep_rows(t, e)
        x = t["x_before"][rr]
        for lo, hi, name in ((1140, 1300, "brick"), (1300, 1445, "pit2"), (1445, 1560, "gpair")):
            sel = [p for p in range(len(rr)) if lo <= x[p] < hi]
            if not sel:
                continue
            out = []
            for p in sel:
                r = rr[p]
                held = p > 0 and HAS_A[t["action"][rr[p - 1]]]
                out.append(f"{x[p]}:{SHORT[t['action'][r]]}{'*' if t['random'][r] else ''}{'H' if held else ''}:"
                           f"{'GUDA?'[int(ph[r])]}{int(y[r])}")
            print(f"c{call} e{e:2d} {name:5s} (max {er['max_x']:4d} {er['end'][:4]}): " + " ".join(out))
        print()
