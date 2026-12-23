import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples
from layout import make_cells
from netbuild import build, run_code, A_RUN, A_JUMP
from script1 import JUMP_ZONES, S_END, zone_of
np.set_printoptions(linewidth=250, suppress=True, precision=2)
data = samples([0])
cells = make_cells(JUMP_ZONES, S_END, data, verbose=True)
base = dict(np.load("base.npz"))
w = build(base, cells, stripes=(14, 13))
np.savez("work/try1.npz", **w)
print("cells", len(cells))
# check on every recorded decision: does the network press A exactly in the jump zones?
call, ep, s, code = data
q, h2 = run_code(w, code)
act = q.argmax(1)
want = np.array([A_JUMP if zone_of(v) else A_RUN for v in s])
known = s <= S_END
active = (h2[:, :len(cells)] > 0).sum(1)
print("decisions", len(s), "| no place cell active:", (active == 0).sum(), "| actions used:", np.bincount(act, minlength=12))
bnd = np.array(sorted({v for a, b, _ in JUMP_ZONES for v in (a, b)}))
dist_b = np.abs(s[:, None] - bnd[None]).min(1)
bad = (act != want) & known
print("wrong action:", bad.sum(), "| of them farther than 8 px from a zone edge:", (bad & (dist_b > 8)).sum())
t = load_trace(0)
for i in np.flatnonzero(bad & (dist_b > 8)):
    print(f"   ep {ep[i]:2d} step {t['step'][i]:4d} x {t['x_before'][i]:5d} s {s[i]:7.1f} want {want[i]} got {act[i]} active {active[i]} qJ {q[i,4]:.2f} qR {q[i,3]:.2f}")
