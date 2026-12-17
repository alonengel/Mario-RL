"""Selectivity of single-unit levers (statistics on recorded call-001/000 states, no search): for unit u and target
action a, every row where u > 0 and try1 does not already pick a has a flip threshold t = (Qmax - Q[a]) / h_u, i.e. the
W9[a,u] increase at which a becomes the argmax. Compares the thresholds of the intended rows with the distribution of
thresholds of all other MID/HIGH rows, split by zone."""
import numpy as np
from syn2 import HERE, SHORT, load, find

LEVERS = {
    "u382 -> R+A+B (P1pit part 1)": (382, 4, [(8, 1091, None), (16, 1093, None), (18, 1096, None)]),
    "u137 -> R+A+B (E137)": (137, 4, [(3, 1491, 185), (15, None, 126), (15, None, 127)]),
    "u349 -> R+A+B (E349)": (349, 4, [(15, None, 124), (15, None, 125), (16, 1101, 136)]),
}
out = []
for name, (u, a, targets) in LEVERS.items():
    out.append(f"\n=== {name}")
    for call in (1, 0):
        d = load(call)
        h = d["h"][:, u]
        q = d["q_ref"]
        t = (q.max(1) - q[:, a]) / np.where(h > 0, h, np.nan)
        cand = (h > 0) & (d["a_ref"] != a)
        if call == 1:
            tt = []
            for e, x, pos in targets:
                j = find(d, e, x, pos)
                j = j[0] if isinstance(j, list) else j
                tt.append(t[j])
                out.append(f"  target ep {e} pos {d['pos'][j]} x {d['x'][j]}: h_u {h[j]:.2f}, gap {q[j].max() - q[j, a]:.2f}, "
                           f"threshold {t[j]:.3f} (try1 {SHORT[d['a_ref'][j]]})")
            tmax = np.nanmax(tt)
        for reg in ("HIGH", "MID", "LOW"):
            s = cand & (d["reg"] == reg)
            if s.sum() == 0:
                continue
            below = s & (t <= tmax)
            zones = {}
            for j in np.flatnonzero(below):
                zones[d["zone"][j]] = zones.get(d["zone"][j], 0) + 1
            out.append(f"  call {call:03d} {reg}: rows with u>0 and another argmax {int(s.sum())}; flip at or below the largest "
                       f"target threshold ({tmax:.3f}): {int(below.sum())} [" + ", ".join(f"{k} {v}" for k, v in
                                                                                       sorted(zones.items(), key=lambda kv: -kv[1])) + "]")
            # how many would flip at half the largest target threshold
            out.append(f"       ... at 0.5x / 0.75x of it: {int((s & (t <= 0.5 * tmax)).sum())} / {int((s & (t <= 0.75 * tmax)).sum())}")
txt = "\n".join(out)
print(txt)
(HERE / "s7_thresholds.txt").write_text(txt, encoding="utf-8")
