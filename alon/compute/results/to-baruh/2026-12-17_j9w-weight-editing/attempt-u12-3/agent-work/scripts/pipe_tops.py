"""Where does Mario stand on top of pipes 3 / 4 in call 000 (jump-phase labels)? Lists rows and active units."""
import numpy as np

from common import NAMES, ROOT, load_trace

t, _ = load_trace(0)
lab = np.load(ROOT / "work/analysis/jump-phase/labels.npz")
loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
rows, h = z["rows"], z["h"]
pos_of = {r: j for j, r in enumerate(rows)}
phase, feet = lab["phase"], loc["y"]
x, ep, act = t["x_before"], t["episode"], t["action"]
for name, lo, hi, top in (("pipe3 top", 724, 775, 50), ("pipe4 top", 900, 950, 50), ("pipe2 top", 596, 650, 56)):
    sel = np.flatnonzero((x >= lo) & (x <= hi) & (phase == 0) & (np.abs(feet - top) <= 2))
    print(f"{name}: {len(sel)} GROUND rows with feet ~{top}; episodes {sorted(set(ep[sel].tolist()))}")
    for r in sel[:40]:
        j = pos_of.get(r)
        act_units = ""
        if j is not None:
            hv = h[j]
            top_units = np.argsort(-hv)[:10]
            act_units = " ".join(f"{u}:{hv[u]:.0f}" for u in top_units if hv[u] > 1)
        print(f"   ep {ep[r]:2d} pos {t['step'][r]:4d} x {x[r]:4d} feet {feet[r]:5.1f} {NAMES[act[r]]:6s} Qmax {t['q'][r].max():6.1f} "
              f"down-gap {t['q'][r].max() - t['q'][r][10]:5.2f} | {act_units}")
