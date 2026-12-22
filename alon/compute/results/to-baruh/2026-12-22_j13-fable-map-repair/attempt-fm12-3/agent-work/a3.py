import sys
import numpy as np
from common import *
np.set_printoptions(linewidth=220, precision=2, suppress=True)
call = int(sys.argv[1]); epi = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
start = int(sys.argv[4]) if len(sys.argv) > 4 else None   # optional: first index offset from end
t, r = load_trace(call)
idx = np.flatnonzero(t["episode"] == epi)
sel = idx[-n:] if start is None else idx[start:start + n]
for g in range(0, len(sel), 6):
    grp = sel[g:g + 6]
    print("   ".join(f"s{t['step'][i]:4d} x{t['x_before'][i]:5d}  " for i in grp))
    print(show_side([t["picture"][i] for i in grp]))
    print("   ".join(f"{(ACT[t['action'][i]] + ('*' if t['random'][i] else '')):16s}" for i in grp))
    for i in grp:
        q = t["q"][i]
        o = np.argsort(-q)[:4]
        print(f"   s{t['step'][i]} top: " + ", ".join(f"{ACT[k]} {q[k]:.2f}" for k in o) + f" | min {q.min():.2f}")
    print()
