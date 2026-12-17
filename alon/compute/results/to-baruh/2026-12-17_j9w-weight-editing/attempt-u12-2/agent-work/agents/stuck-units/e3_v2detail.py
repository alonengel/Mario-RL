"""Details of variants: new greedy by stuck cluster, list of inter/normal changes."""
import sys
import numpy as np
from common import NAMES
from evaltool import evaluate, list_changes, data

d = data()
w = d["w"]
x, ep, step = d["x"], d["ep"], d["step"]
Qb = d["Qb"]
mq = Qb.max(1)
U = [322, 349, 367, 379]
rows = [int(r) for r in sys.argv[1].split(",")]
delta = float(sys.argv[2])
wn = {k: v.copy() for k, v in w.items()}
for r in rows:
    for h in U:
        wn["9.weight"][r, h] += np.float32(delta)
out = evaluate(wn, f"rows {rows} delta {delta}", verbose=False)
gn = out["gn"]
for nm, lo, hi in [("<400", 0, 400), ("483-560", 480, 561), ("561-600", 561, 601), ("608-640", 601, 641), ("641-712", 641, 712),
                   ("712-725", 712, 726), ("760-830", 760, 831), ("831-887", 831, 888), ("888-900", 888, 901), (">900", 901, 5000)]:
    m = (mq < 5) & (x >= lo) & (x < hi)
    cnt = np.bincount(gn[m], minlength=12)
    print(f"  stuck {nm:8s} n={m.sum():5d}:", {NAMES[a]: int(cnt[a]) for a in np.argsort(-cnt) if cnt[a]})
print("inter/normal changes:")
list_changes(out, (1, 2), maxn=200)
