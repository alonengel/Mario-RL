"""When does the awake network choose left or an idle action, and by how much? (baseline trace)"""
import numpy as np

from feat import labels
from lib import ACT, load

np.set_printoptions(linewidth=220, precision=2, suppress=True)
res, t = load(0)
L = labels(t)
h, q = t["hidden"], t["q"]
non = (h > 0.05).sum(1)
alive = (non >= 40) & L["ok"]
RT, LF, ID = [1, 2, 3, 4], [6, 7, 8, 9], [0, 10, 11]
best_r = q[:, RT].max(1)
mL = q[:, LF].max(1) - best_r
mI = q[:, ID].max(1) - best_r
m5 = q[:, 5] - best_r
P = [50, 75, 90, 95, 99]
a = q.argmax(1)
for name, sel, mar in (("left", np.isin(a, LF), mL), ("idle (noop/down/up)", np.isin(a, ID), mI), ("A alone", a == 5, m5)):
    m = alive & sel
    print(f"{name}: chosen in {m.sum()} of {alive.sum()} awake states; margin over the best right action pct{P}: {np.percentile(mar[m], P)}")
    for cn, c in (("ground", L["below"]), ("air", ~L["below"]), ("enemy<=3 ahead", L["edist"] <= 3), ("no enemy<=6", L["edist"] > 6)):
        mm = m & c
        base = alive & c
        print(f"     {cn:16s}: {mm.sum():4d} of {base.sum():5d} ({mm.sum() / max(base.sum(), 1):.2f})  margin median {np.median(mar[mm]) if mm.any() else 0:.2f}")
print("\nawake states: gap between the best right action and the best of all, when the best is not a right action:")
m = alive & ~np.isin(a, RT)
print("  n", m.sum(), "pct", P, np.percentile(q[m].max(1) - best_r[m], P))
# which right action would replace
print("  replacement right action:", np.bincount(np.array(RT)[q[m][:, RT].argmax(1)], minlength=5)[1:], "(R, R+A, R+B, R+A+B)")
