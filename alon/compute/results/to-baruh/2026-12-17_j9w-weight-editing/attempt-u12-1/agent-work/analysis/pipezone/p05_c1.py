"""C1 (unit 0 = relu(pre153 - 12) -> +0.35 R+A+B) in a call: where it is active and which decisions it decides.
Compares try1 with E1only (= try1 without C1) on the same recorded observations.
Usage: python p05_c1.py CALL"""
import sys
import numpy as np
from pzc import load, SHORT, HOLDS_A, HERE, apref

call = int(sys.argv[1])
res, tr, z = load(call)
c = np.load(HERE / f"cache_{call:03d}.npz")
rows = c["rows"]
H = c["H_try1"].astype(np.float32)
Qt, Qe = c["Q_try1"], c["Q_E1only"]
gt, ge = Qt.argmax(1), Qe.argmax(1)
h0 = H[:, 0]
xb = tr["x_before"][rows]
print(f"call {call}: rows {len(rows)}; h0>0 in {(h0 > 0).sum()} rows; C1 changes greedy in {(gt != ge).sum()} rows "
      f"(nonA->A {(~HOLDS_A[ge] & HOLDS_A[gt]).sum()}, A->nonA {(HOLDS_A[ge] & ~HOLDS_A[gt]).sum()})")
for lo, hi in ((0, 430), (430, 600), (600, 722), (722, 820), (820, 900), (900, 3200)):
    m = (xb >= lo) & (xb < hi)
    print(f"  x {lo}-{hi}: rows {m.sum()}, h0>0 {(m & (h0 > 0)).sum()}, max h0 {h0[m].max() if m.any() else 0:.1f}, changed {(m & (gt != ge)).sum()}")
print("\n ep step    x row  dy G a_run | taken | E1only -> try1 | h0  aP(E1only) aP(try1) | A-flip")
for k in np.flatnonzero(gt != ge):
    i = rows[k]
    fl = "G" if z["on_ground"][i] else ("^" if z["ascending"][i] else ("v" if z["descending"][i] else "-"))
    flip = ""
    if HOLDS_A[ge[k]] != HOLDS_A[gt[k]]:
        flip = "nonA->A" if HOLDS_A[gt[k]] else "A->nonA"
    print(f" {tr['episode'][i]:2d} {tr['step'][i]:4d} {tr['x_before'][i]:4d} {z['mario_row_bottom'][i]:3d} {z['dy'][i]:3.0f} {fl} {z['a_run'][i]:3d} |"
          f" {SHORT[tr['action'][i]]:3s}{'*' if tr['random'][i] else ' '} | {SHORT[ge[k]]:3s} -> {SHORT[gt[k]]:3s} | {h0[k]:5.1f} {apref(Qe[k])[0]:+6.2f} {apref(Qt[k])[0]:+6.2f} | {flip}")
