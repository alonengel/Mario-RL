import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from goomba import goomba_cols

call = sys.argv[1]
eps = [int(e) for e in sys.argv[2].split(",")]
t, r = load_trace(call)
for e in eps:
    m = np.flatnonzero((t["episode"] == e) & (t["x_before"] >= 700) & (t["x_before"] <= 723))
    out = []
    for i in m[:30]:
        g = [c for c in goomba_cols(t["picture"][i]) if c < 45]
        out.append(f"{int(t['step'][i])}:{NAMES[int(t['action'][i])]}{g if g else ''}")
    print(f"ep {e} (max {r['episodes'][e]['max_x']}):", " ".join(out))
