"""Regression check at the first Goomba (step 1's main gain): for each candidate, every call-001 / call-000 row in
x 150-345 where try1 makes a fresh press (A free, A-action) or a release (A held, non-A action), and whether the edit
changes the A state there. Offline, recorded states."""
import numpy as np
from syn2 import HERE, HAS_A, SHORT, load, apply
from s3_eval import E

names = ["P1pit", "P2pit", "E137", "E349", "E322", "P1pit+E137", "P1pit+E137+E349"]
out = []
for call in (1, 0):
    d = load(call)
    zone = (d["x"] >= 150) & (d["x"] <= 345) & (d["reg"] != "LOW")
    press = zone & ~d["prevA"] & HAS_A[d["a_ref"]] & (d["ph"] == 0)
    release = zone & d["prevA"] & ~HAS_A[d["a_ref"]]
    out.append(f"\ncall {call:03d}: try1 ground presses in x 150-345 (MID/HIGH): {int(press.sum())}; releases: {int(release.sum())}")
    for nm in names:
        W9, b9 = apply(E[nm])
        an = (d["h"] @ W9.T + b9).argmax(1)
        lost_p = press & ~HAS_A[an]
        lost_r = release & HAS_A[an]
        s = f"  {nm:16s} presses removed {int(lost_p.sum())}, releases removed {int(lost_r.sum())}"
        for j in np.flatnonzero(lost_p | lost_r):
            s += f" | ep {d['ep'][j]} pos {d['pos'][j]} x {d['x'][j]} {SHORT[d['a_ref'][j]]}->{SHORT[an[j]]}"
        out.append(s)
txt = "\n".join(out)
print(txt)
(HERE / "s8_goomba1.txt").write_text(txt, encoding="utf-8")
