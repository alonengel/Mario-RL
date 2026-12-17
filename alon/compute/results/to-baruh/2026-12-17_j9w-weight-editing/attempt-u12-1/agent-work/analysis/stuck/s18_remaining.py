"""For a candidate: list rows in given situations whose NEW greedy action is not a right action (R, RA, RB, RAB).
Usage: python work/analysis/stuck/s18_remaining.py CAND SIT [SIT ...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, qnew, base, SHORT, HOLDS_R  # noqa: E402
from cands import CANDS  # noqa: E402

name, sits = sys.argv[1], sys.argv[2:]
D = load(0)
w = CANDS[name]({k: v.copy() for k, v in base().items()})
Qn = qnew(w["9.weight"], w["9.bias"], D["H"])
g1 = Qn.argmax(1)
z, H = D["z"], D["H"]
for s in sits:
    m = np.flatnonzero((D["lab"] == s) & ~HOLDS_R[g1])
    print(f"=== {s}: {len(m)} rows with a non-right new greedy action")
    for i in m[:60]:
        o = np.argsort(-Qn[i])
        print(f"   ep {D['ep'][i]:2d} step {D['st'][i]:4d} x {D['xb'][i]:4d} feet {z['mario_row_bottom'][i]:3d} dy {z['dy'][i]:5.1f} g{int(z['on_ground'][i])} "
              f"new {SHORT[g1[i]]:>3s} | new top3 " + " ".join(f"{SHORT[a]}={Qn[i,a]:.2f}" for a in o[:3]) +
              f" | RA def {Qn[i].max()-Qn[i,2]:.2f} | h379 {H[i,379]:.1f} h367 {H[i,367]:.1f}")
