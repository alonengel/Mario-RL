"""Statistics only. Top rows (both calls) by one unit's pre-activation, with situation columns, to see what the unit
responds to. Also prints the unit's pre-activation around every landing (first on-ground row after >= 2 airborne
rows), aligned on the landing (k = -2..+2), split by whether A was held at the landing.
Usage: python work/analysis/g1/g13_top_rows.py UNIT [N]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, SH  # noqa: E402

u = int(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rows = []
for call in (0, 1):
    d = load_call_data(call)
    p = d["pre"][:, u]
    for i in np.argsort(-p)[:N]:
        st = 'G' if d['on_ground'][i] else ('^' if d['ascending'][i] else ('v' if d['descending'][i] else '-'))
        rows.append((p[i], call, d["episode"][i], d["step"][i], d["x_before"][i], st, d["mario_row_bottom"][i],
                     d["a_held_prev"][i], SH[d["g1"][i]], d["Q1"][i].max()))
rows.sort(key=lambda r: -r[0])
seen = set()
print(f"unit {u}: top rows (pre, call, ep, step, x, posture+feet, a_prev, try1 greedy, qmax); call-1 duplicates of call-0 rows skipped")
for r in rows:
    key = (r[2], r[3], r[4])
    if key in seen:
        continue
    seen.add(key)
    print(f"  {r[0]:6.2f}  c{r[1]} ep {r[2]:2d} s{r[3]:4d} x{r[4]:5d} {r[5]}{r[6]:3d} a_prev {r[7]:2d} {r[8]:3s} qmax {r[9]:6.1f}")
    if len(seen) >= N:
        break
# landing-aligned profile
print(f"\nlanding-aligned pre-activation of unit {u} (mean over landings; k=0 is the first on-ground row):")
for call in (0, 1):
    d = load_call_data(call)
    p = d["pre"][:, u]
    g = d["on_ground"].astype(bool)
    ep = d["episode"]
    for region, (lo, hi) in (("G1 x240-300", (240, 300)), ("x 300-1000", (300, 1000)), ("x>=1000", (1000, 9999)), ("x<240", (0, 240))):
        for held in (1, 0):
            acc = []
            for i in range(2, len(g) - 2):
                if g[i] and not g[i - 1] and not g[i - 2] and ep[i - 2] == ep[i] == ep[i + 2] and d["a_held_prev"][i] == held \
                        and lo <= d["x_before"][i] < hi and d["Q1"][i].max() > 5:
                    acc.append(p[i - 2:i + 3])
            if acc:
                a = np.array(acc)
                print(f"  call {call} {region:11s} A held at landing={held}: n {len(a):3d}  k-2..k+2 mean " +
                      " ".join(f"{v:6.2f}" for v in a.mean(0)) + "   frac(k0 > 7) " + f"{(a[:, 2] > 7).mean():.2f}")
