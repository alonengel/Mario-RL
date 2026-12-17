"""Where does unit 122 fire beyond the first Goomba, and did the E2 penalty (0.18*h122 on R+A+B) flip decisions there?
python u122_late.py CALL"""
import sys

import numpy as np

from common import NAMES, ROOT, load_trace, load_weights

call = int(sys.argv[1])
t, res = load_trace(call)
h = t["hidden"].astype(np.float32)
q, act, x, ep, rnd = t["q"], t["action"], t["x_before"], t["episode"], t["random"]
maxx = {r["episode"]: r["max_x"] for r in res["episodes"]}
sel = np.flatnonzero((h[:, 122] > 2) & (x > 400))
print(f"call {call}: rows with h122 > 2 beyond x 400: {len(sel)}")
for r in sel:
    pen = 0.18 * h[r, 122]
    qa = q[r].copy()
    qa[4] += pen  # Q without the E2 penalty
    a_without = int(qa.argmax())
    flag = " <-- E2 changed this decision" if a_without != act[r] and not rnd[r] else ""
    print(f"  ep {ep[r]:2d} (max {maxx[ep[r]]:4d}) x {x[r]:4d} h122 {h[r, 122]:5.1f} act {NAMES[act[r]]:6s}"
          f"{'*' if rnd[r] else ' '} without-E2 {NAMES[a_without]:6s}{flag}")
