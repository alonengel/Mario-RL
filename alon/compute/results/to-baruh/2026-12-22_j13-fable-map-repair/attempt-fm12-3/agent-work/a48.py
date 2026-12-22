"""Left / idle actions in a trace: how often, with what Q margin over the best right-moving action, and where. usage: a48.py CALL"""
import sys
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1]) if len(sys.argv) > 1 else 2
t, r = load_trace(call); d = describe_all(t)
q = t["q"]; g = q.argmax(1); x = t["x_before"]
keep = t["step"] < 400
RT = [1, 2, 3, 4]; LF = [6, 7, 8, 9]; ID = [0, 5, 10, 11]
print("greedy shares (first 400 steps/episode): right %.3f left %.3f idle(noop,A,down,up) %.3f" % (np.isin(g[keep], RT).mean(), np.isin(g[keep], LF).mean(), np.isin(g[keep], ID).mean()))
print("greedy hist:", np.bincount(g[keep], minlength=12))
bestR = q[:, RT].max(1); bestL = q[:, LF].max(1); bestI = q[:, ID].max(1)
mL = keep & np.isin(g, LF)
print("when left is greedy: margin over best right action, pct 10/25/50/75/90/99:", np.percentile((bestL - bestR)[mL], [10, 25, 50, 75, 90, 99]))
mI = keep & np.isin(g, ID)
print("when idle is greedy: margin over best right action, pct 10/25/50/75/90/99:", np.percentile((bestI - bestR)[mI], [10, 25, 50, 75, 90, 99]))
gr = d["ground"]
for name, m in [("ground", gr), ("air", ~gr)]:
    print(f"  {name}: left share {np.isin(g[keep & m], LF).mean():.3f} idle share {np.isin(g[keep & m], ID).mean():.3f}")
print("left-greedy by x zone (per 300 px):", np.histogram(x[mL], bins=np.arange(0, 3300, 300))[0])
print("all decisions by x zone:           ", np.histogram(x[keep], bins=np.arange(0, 3300, 300))[0])
# what is ahead when left is chosen on the ground
print("left on ground: enemy dx<=3: %.2f, wall dx<=2: %.2f, pit dx<=2: %.2f" % ((d["e_dx"][mL & gr] <= 3).mean(), (d["wall_dx"][mL & gr] <= 2).mean(), (d["pit_dx"][mL & gr] <= 2).mean()))
print("mean max-Q when left greedy: %.1f; overall %.1f" % (q.max(1)[mL].mean(), q.max(1)[keep].mean()))
print("left greedy with max-Q < 10: %.2f" % (q.max(1)[mL] < 10).mean())
