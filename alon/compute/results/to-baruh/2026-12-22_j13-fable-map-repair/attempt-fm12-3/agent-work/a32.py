"""Landing features that are NOT fooled by pits: for all channels at cells near (10,7):
P(active | L1), P(| L2), P(| L3), P(| S), P(| Mario in air & pit below), P(| in air, no pit), P(| rising rows 7-9)."""
import sys
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
tau = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
z = np.load("work/c3_base.npz"); c3, rows, keepidx = z["c3"], z["rows"], z["keep"]
L = np.load("work/labels_base.npz"); ok = L["ok"]
t, _ = load_trace(0); d = describe_all(t)
s, valid = stacks(t); sk = s[keepidx]
dk = {k: v[keepidx] for k, v in d.items()}
mc = dk["mc"]; gr = dk["ground"]
r0, r1, r2, r3 = rows.T
at10 = ok & (r3 == 10) & gr & (mc == 7)
pit = (sk[:, :, 11, 4:11] == 0).any(axis=(1, 2))
cls = {
 "L1": at10 & (r2 < 10) & ~pit, "L2": at10 & (r2 == 10) & (r1 < 10) & ~pit, "L3": at10 & (r2 == 10) & (r1 == 10) & (r0 < 10) & ~pit,
 "S": at10 & (r2 == 10) & (r1 == 10) & (r0 == 10) & ~pit,
 "S+pit": at10 & (r2 == 10) & (r1 == 10) & (r0 == 10) & pit,
 "air+pit": ok & (r3 <= 9) & pit, "air nopit": ok & (r3 <= 9) & ~pit, "rise r7-9": ok & (r3 >= 7) & (r3 <= 9) & (r2 > r3) & (mc == 7),
 "othercol gnd": ok & (r3 == 10) & gr & (mc != 7),
}
print({k: int(v.sum()) for k, v in cls.items()})
A = c3 > tau
P = {n: A[m].mean(0) for n, m in cls.items()}
neg = np.max([P[n] for n in ("S", "S+pit", "air+pit", "air nopit", "rise r7-9", "othercol gnd")], 0)
for target in ("L1", "L2"):
    score = P[target] - 1.5 * neg
    mask = np.full(score.shape, -9.0); mask[:, 3:7, 2:6] = score[:, 3:7, 2:6]
    idx = np.argsort(-mask.ravel())[:22]
    print(f"\nbest for {target}:  feature | " + " ".join(f"{n:>10s}" for n in P))
    for i in idx:
        k, R, C = np.unravel_index(i, mask.shape)
        print(f" ch {k:2d} ({R},{C}) | " + " ".join(f"{P[n][k, R, C]:10.2f}" for n in P))
