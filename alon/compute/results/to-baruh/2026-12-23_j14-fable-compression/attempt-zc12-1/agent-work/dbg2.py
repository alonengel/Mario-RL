import sys, importlib, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples
from layout import make_cells
from netbuild import build, run_code
np.set_printoptions(linewidth=250, suppress=True, precision=2)
mod = importlib.import_module("script2")
data = samples([0, 1]); call, ep, s, code = data
cells = make_cells(mod.JUMP_ZONES, 1390.0, data)
w = build(dict(np.load("base.npz")), cells, stripes=(14, 13))
q, h2 = run_code(w, code)
cs = np.array([c["s"] for c in cells]); lab = np.array([c["label"] for c in cells]); R = np.array([c["R"] for c in cells])
T = np.array([c["t"] for c in cells])
print("cells around pipe 3 foot:")
for k in np.flatnonzero((cs > 540) & (cs < 700)):
    print(f"  cell {k} s {cs[k]:6.1f} {'JUMP' if lab[k] else 'run '} R {R[k]:.2f} nbr {cells[k]['nbr']:.2f} dconf {cells[k]['dconf']:.2f} games {cells[k]['games']}")
sel = np.flatnonzero((call == 0) & (ep == 15) & (np.abs(s - 600.5) < 0.6))
print("probe game 15 standing at pipe 3: frames", len(sel))
for i in sel[:8]:
    d = np.linalg.norm(T - code[i], axis=1)
    act = np.flatnonzero(h2[i, :len(cells)] > 0)
    print("  true-distance to cells:", [(int(cs[k]), 'J' if lab[k] else 'r', round(float(d[k]), 2), round(float(h2[i, k]), 2)) for k in act])
# all standing-still frames at the pipe-3 foot from both calls: which action?
t0, t1 = load_trace(0), load_trace(1)
x = np.concatenate([t0["x_before"], t1["x_before"]])
m = np.flatnonzero((x == 722) & (s > 585) & (s < 615))
act = q[m].argmax(1)
print("all decisions with Mario at x=722 (foot of pipe 3):", len(m), "| jump chosen:", int((act == 4).sum()), "| run chosen:", int((act == 3).sum()))
for c_, e_ in sorted(set(zip(call[m], ep[m]))):
    mm = m[(call[m] == c_) & (ep[m] == e_)]
    print(f"   call {c_} game {e_:2d}: s {s[mm].min():.0f}-{s[mm].max():.0f} n {len(mm):3d} jump {int((q[mm].argmax(1)==4).sum()):3d} run {int((q[mm].argmax(1)==3).sum()):3d}")
