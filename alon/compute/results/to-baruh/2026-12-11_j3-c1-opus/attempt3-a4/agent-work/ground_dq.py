"""dQ of on-ground decisions that would start a jump (previous action 0), versus x, near a given obstacle."""
import sys, numpy as np
sys.path.insert(0, "<packet>/work")
from contrib import load
from mario_y import bottoms
call = sys.argv[1]; lo, hi, step = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
t = load(call)
bot = bottoms(t)
np.save(f"<packet>/work/bottom_{call}.npy", bot)
x = t["x_before"]
ground = bot >= 70
sel = ground & (t["prev"] == 0) & ~t["random"].astype(bool)
for b in range(lo, hi, step):
    m = sel & (x >= b) & (x < b + step)
    if m.sum():
        dq = t["dq"][m]
        print(f"x {b}-{b+step-1}: n {m.sum():3d}  press {np.mean(t['action'][m]==1):.0%}  dQ mean {dq.mean():+.2f}  min {dq.min():+.2f}  max {dq.max():+.2f}  ",
              " ".join(f"{v:+.1f}" for v in np.sort(dq)))
