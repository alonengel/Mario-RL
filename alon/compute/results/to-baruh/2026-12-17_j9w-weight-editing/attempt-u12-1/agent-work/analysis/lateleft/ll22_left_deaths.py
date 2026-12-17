"""(a) Deaths with a greedy (non-random) left action in the last N decisions, per call: each left decision with its
distance to the end, x, feet row, recorded Q max (Q < 0: the network already 'knows' it is dead), and a class:
  post-mortem = Q max < 20 or Mario already below ground level (feet > 74 or not found while falling)
  terminal    = within the last 2 decisions and not post-mortem (last move before contact)
  earlier     = 3..N decisions before the end
(b) Speed effect of left actions in the air by zone: mean change of dx (next dx - previous dx), left vs right vs none.
Usage: python work/analysis/lateleft/ll22_left_deaths.py [N=10]"""
import sys
import numpy as np
from lllib import load, LEFT, NAMES, zone_of, ZNAMES, ZONES

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
for call in (0, 1, 2, 3):
    d = load(call)
    tr, z, res = d["tr"], d["z"], d["res"]
    print(f"\n=== call {call}: deaths with greedy left in the last {N} decisions")
    nd = 0
    for r in res["episodes"]:
        if r["end"] != "died":
            continue
        e = r["episode"]
        m = np.flatnonzero(tr["episode"] == e)[-N:]
        items = []
        for k, i in enumerate(m):
            a = int(tr["action"][i])
            if a in LEFT and not tr["random"][i]:
                togo = len(m) - k
                qm = float(tr["q"][i].max())
                feet = int(z["mario_row_bottom"][i])
                cls = "post-mortem" if (qm < 20 or feet > 74) else ("terminal" if togo <= 2 else "earlier")
                items.append(f"-{togo}:x{int(tr['x_before'][i])}:{NAMES[a]}:f{feet}:Q{qm:.0f}:{cls}")
        if items:
            nd += 1
            print(f"  e{e:2d} max {r['max_x']:4d} {ZNAMES[zone_of(r['max_x'])]:7s}: " + " ".join(items))
    print(f"  total: {nd}")

print("\n=== (b) air speed change per decision (calls 0-3, non-random, airborne, previous dx >= 8)")
acc = {}
for call in (0, 1, 2, 3):
    d = load(call)
    tr, z = d["tr"], d["z"]
    air = z["airborne"].astype(bool)
    dxp, dxn = z["dx_prev"], z["dx"]
    zz = zone_of(tr["x_before"])
    a = tr["action"]
    ok = air & ~tr["random"] & np.isfinite(dxp) & np.isfinite(dxn) & (dxp >= 8)
    for zi in range(len(ZONES)):
        for grp, acts in (("left", LEFT), ("right", [1, 2, 3, 4]), ("none", [0, 5, 10, 11])):
            m = ok & (zz == zi) & np.isin(a, acts)
            if m.any():
                acc.setdefault((zi, grp), []).append(dxn[m] - dxp[m])
for zi, (zn, _, _) in enumerate(ZONES):
    s = []
    for grp in ("left", "right", "none"):
        v = acc.get((zi, grp))
        if v:
            v = np.concatenate(v)
            s.append(f"{grp} {v.mean():+.2f} (n {len(v)})")
    if s:
        print(f"  {zn:8s} " + " | ".join(s))
