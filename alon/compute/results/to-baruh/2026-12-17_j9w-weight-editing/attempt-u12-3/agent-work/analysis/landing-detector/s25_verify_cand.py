"""Consistency check of the saved candidate (cand_ld_on_try1.npz = work/try1.npz + unit LD): (1) only unit 116's
7.weight row, 7.bias entry and 9.weight column differ from try1; (2) exact forward() on rebuilt call-001 rows gives
h_116 equal to the offline estimate from the cached features and Q_new = Q_recorded + h * w9_col (max abs error),
and the same argmax changes. Forward pass only (mario_tool.forward via common.run_forward); no game play."""
import numpy as np
from ld_common import load, load_weights, ROOT, HERE
from common import run_forward

U = np.load(HERE / "ld_unit.npz")
u = int(U["unit"])
cand = load_weights(HERE / "cand_ld_on_try1.npz")
t1 = load_weights(ROOT / "work/try1.npz")
for k in t1:
    diff = np.argwhere(cand[k] != t1[k])
    print(f"{k}: {len(diff)} entries differ" + (f" (rows/cols {np.unique(diff[:, 0]).tolist()[:5]} / "
                                                  f"{np.unique(diff[:, -1]).tolist()[:5]})" if len(diff) else ""))
d = load(hidden=True, call=1)
w7 = U["w7_row"].astype(np.float64)
nz = np.flatnonzero(w7)
h_off = np.maximum(0, d["F"][:, nz].astype(np.float64) @ w7[nz] + float(U["b7"]))
Q_off = d["Q"] + h_off[:, None] * U["w9_col"].astype(np.float64)[None, :]
rows_full = d["R"]
_, q, hh = run_forward(cand, d["t"], rows_full)
print("max |h116 exact - offline| =", float(np.abs(hh[:, u] - h_off).max()))
print("max |Q exact - offline| =", float(np.abs(q - Q_off).max()))
print("argmax agreement exact vs offline:", float((q.argmax(1) == Q_off.argmax(1)).mean()))
print("rows where unit fires (exact):", int((hh[:, u] > 0).sum()), " offline:", int((h_off > 0).sum()))
print("argmax changes vs recorded (exact):", int((q.argmax(1) != d["Q"].argmax(1)).sum()))
other = [j for j in range(512) if j != u]
print("max |other hidden exact - recorded| =", float(np.abs(hh[:, other] - d["H"][:, other]).max()))
