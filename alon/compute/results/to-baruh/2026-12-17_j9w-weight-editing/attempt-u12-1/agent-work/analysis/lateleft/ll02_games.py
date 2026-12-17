"""Per game: call-2 vs call-3 outcome, the first decision where the two calls differ, landmarks passed, and the late
(x >= 950) greedy-left decisions of call 2 (and of the step-2 network on call-3 observations).
Usage: python work/analysis/lateleft/ll02_games.py"""
import numpy as np
from lllib import load, LEFT, NAMES, left_lead, zone_of, ZNAMES

LM = [("950", 950), ("pit1", 1136), ("block", 1290), ("pit2", 1424), ("gpair", 1560)]
d2, d3 = load(2), load(3)


def ep_rows(d, e):
    return np.flatnonzero(d["tr"]["episode"] == e)


def passed(mx):
    return "".join("X" if mx >= v else "." for _, v in LM)


print("landmarks: " + " ".join(n for n, _ in LM) + "  (X = max x beyond)")
print(f"{'g':>2s} | {'c2 max':>6s} {'lm':5s} | {'c3 max':>6s} {'lm':5s} | first divergence c2/c3 (step x zone c2-action c3-action)"
      f" | first greedy-left in c2")
for e in range(30):
    r2, r3 = ep_rows(d2, e), ep_rows(d3, e)
    m2 = d2["res"]["episodes"][e]["max_x"]
    m3 = d3["res"]["episodes"][e]["max_x"]
    a2, a3 = d2["tr"]["action"][r2], d3["tr"]["action"][r3]
    n = min(len(r2), len(r3))
    diff = np.flatnonzero(a2[:n] != a3[:n])
    if len(diff):
        k = diff[0]
        i2 = r2[k]
        dv = (f"s{int(d2['tr']['step'][i2])} x{int(d2['tr']['x_before'][i2])} {ZNAMES[zone_of(d2['tr']['x_before'][i2])]} "
              f"{NAMES[a2[k]]}/{NAMES[a3[k]]}")
    else:
        dv = "none"
    q = d2["tr"]["q"][r2]
    gl = np.flatnonzero(np.isin(q.argmax(1), LEFT) & ~d2["tr"]["random"][r2])
    fl = (f"s{int(d2['tr']['step'][r2[gl[0]]])} x{int(d2['tr']['x_before'][r2[gl[0]]])}" if len(gl) else "-")
    print(f"{e:2d} | {m2:6d} {passed(m2)} | {m3:6d} {passed(m3)} | {dv:40s} | {fl}")

for d, label in ((d2, "call 2 recorded"), (d3, "call 3 observations, step-2 greedy")):
    print(f"\n=== late (x >= 950) greedy-left decisions, {label}")
    tr, z = d["tr"], d["z"]
    for e in range(30):
        r = ep_rows(d, e)
        r = r[tr["x_before"][r] >= 950]
        if not len(r):
            continue
        items = []
        for i in r:
            p = d["pos"][i]
            q = tr["q"][i] if d["call"] == 2 else (d["q2"][p] if p >= 0 else None)
            if q is None or tr["random"][i]:
                continue
            g = int(np.argmax(q))
            if g in LEFT:
                gs = "G" if z["on_ground"][i] else ("A" if z["airborne"][i] else "?")
                items.append(f"s{int(tr['step'][i])}:x{int(tr['x_before'][i])}:{NAMES[g]}:{gs}:{left_lead(q):.2f}")
        mx = d["res"]["episodes"][e]["max_x"]
        print(f"g{e:2d} max {mx:4d} late rows {len(r):3d} greedy-left {len(items):2d}: " + " ".join(items))
