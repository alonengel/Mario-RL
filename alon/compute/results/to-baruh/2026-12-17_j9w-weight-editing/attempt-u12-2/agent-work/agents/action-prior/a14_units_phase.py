"""Hidden-unit selectivity by vertical phase (normal+intermediate states), and W9 A-vs-noA contrast per unit."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
feat, exact, idx = load_feat()
w = load_w()
Q, H = q_from_feat(feat, w)
W9, b9 = w["9.weight"], w["9.bias"]
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase = c["phase"]
cat = category(q.max(1))
N = len(x)
same_p = np.r_[False, ep[1:] == ep[:-1]]
prv_phase = np.concatenate([np.array(["?"]), phase[:-1]])
landing = (phase == "G") & (prv_phase == "D") & same_p
active = (H > 0).any(0)
au = np.flatnonzero(active)
sel = cat >= 1
groups = {
    "U": sel & (phase == "U"),
    "D": sel & (phase == "D"),
    "Gland": sel & landing,
    "Gother": sel & (phase == "G") & ~landing,
    "stuck": cat == 0,
}
print({k: int(v.sum()) for k, v in groups.items()})
means = {k: H[v].mean(0) for k, v in groups.items()}
fr = {k: (H[v] > 0).mean(0) for k, v in groups.items()}
# contrast A-holding vs no-A rightward
cA = W9[4] - W9[3]        # R+A+B - R+B
cA2 = W9[2] - W9[1]       # R+A - R
print("unit  U     D     Gland Gother stuck | frac>0 U D Gl Go st | W9[RAB]-W9[RB]  W9[RA]-W9[R]  D-selectivity")
rows = []
for h in au:
    m = [means[k][h] for k in groups]
    f = [fr[k][h] for k in groups]
    dsel = (means["D"][h] + means["Gland"][h]) / 2 - (means["U"][h] + means["Gother"][h]) / 2
    rows.append((dsel, h, m, f))
rows.sort(key=lambda r: -r[0])
for k, r in enumerate(rows[:15] + rows[-10:]):
    dsel, h, m, f = r
    if k == 15:
        print("  ...")
    print(f"{h:4d} " + " ".join(f"{v:5.1f}" for v in m) + " | " + " ".join(f"{v:.2f}" for v in f) +
          f" | {cA[h]: .3f} {cA2[h]: .3f}  {dsel: .2f}")
# hidden contribution to Q[RAB]-Q[RB] by group
for k, v in groups.items():
    d = H[v] @ cA
    print(f"group {k:7s}: hidden part of Q[RAB]-Q[RB] mean {d.mean(): .2f}  (bias part {b9[4]-b9[3]: .3f}); Q[RAB]-Q[RB] p50 {np.median(Q[v,4]-Q[v,3]): .2f}")
