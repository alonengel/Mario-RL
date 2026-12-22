import sys; sys.path.insert(0,"work")
from lib import *; import edits, sim
from lab import labels
call = sys.argv[1]; base = sys.argv[2]
w1 = dict(np.load(base))
t, r = load(call); L = labels(t); S, valid = stacks(t)
H = t["hidden"]; bs = H[:,edits.BB].sum(1); normal = (bs>150) & valid
dr = L["dr"]; has = L["has_m"]
cls = {"descA": has&(dr>0)&L["air"], "jland": has&(dr>0)&L["ground"], "ground": has&(dr==0)&L["ground"], "asc": has&(dr<0), "apex": has&(dr==0)&L["air"]}
A = edits.A_ACT
def fracA(q, m): return np.isin(q[m].argmax(1), A).mean()
q1, _ = run(w1, S)
print("setting            | frac A-actions (normal regime): descA jland ground asc apex | changed decisions in normal")
print(f"{'current':18s} | " + " ".join(f"{fracA(q1, normal&cm):.3f}" for cm in cls.values()))
for eps, kappa in ((2.0,0.04),(2.5,0.05),(3.0,0.06),(3.0,0.04),(4.0,0.08)):
    w2 = edits.e2_no_A_unless_rising(w1, eps, kappa)
    q2, _ = run(w2, S)
    ch = (q2.argmax(1)!=q1.argmax(1)) & normal
    print(f"eps={eps} kappa={kappa:.2f} | " + " ".join(f"{fracA(q2, normal&cm):.3f}" for cm in cls.values()) + f" | {ch.sum()}")
