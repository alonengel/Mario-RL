"""Which units make L+A beat R+A+B / A in the air right after pipes 3 and 4 (normal mode)?"""
import numpy as np

from common import load, SHORT, HAS_L, ROOT

d = load()
ep, step, x, q, act, rnd, H, w = d["ep"], d["step"], d["x"], d["q"], d["act"], d["rnd"], d["H"], d["w"]
W9, b9 = w["9.weight"], w["9.bias"]
top = np.load(ROOT / "work/agents/action-prior/mario_track.npz")["top"]
mq = q.max(1)
air = (top >= 0) & (top < 60)
la_after = ~rnd & (act == 7) & (mq > 40) & air & (((x >= 740) & (x < 800)) | ((x >= 905) & (x < 980)))
other_air = ~rnd & (act != 7) & (mq > 40) & air
print("L+A in air after pipes:", la_after.sum(), " other normal air states:", other_air.sum())
for b_, nm in ((4, "R+A+B"), (5, "A"), (0, "noop")):
    dW = W9[7] - W9[b_]
    C = H[la_after] * dW
    tot = C.sum(1) + b9[7] - b9[b_]
    print(f"\nQ[L+A]-Q[{nm}] in these states: mean {tot.mean():.2f} (min {tot.min():.2f})")
    mc = C.mean(0)
    Co = (H[other_air] * dW).mean(0)
    order = np.argsort(-mc)
    print("  top positive units: unit meanContrib(La states) meanContrib(other air) meanAct(La) meanAct(other air) dW")
    for h in order[:10]:
        print(f"   {h:3d} {mc[h]:7.2f} {Co[h]:7.2f}  {H[la_after, h].mean():6.2f} {H[other_air, h].mean():6.2f} {dW[h]: .3f}")
