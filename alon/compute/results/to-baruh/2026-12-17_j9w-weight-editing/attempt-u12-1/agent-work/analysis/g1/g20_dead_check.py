"""Check the reserved dead units 10, 11, 12 (and unit 0 = C1, unit 139) in both calls: recorded hidden values, max
pre-activation under try1, their current 9.weight columns, and the distribution of pre139 (top values and gaps).
Usage: python work/analysis/g1/g20_dead_check.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1lib import load_call_data, try1  # noqa: E402

w = try1()
for call in (0, 1):
    d = load_call_data(call)
    rec = d["tr"]["hidden"].astype(np.float32)
    for u in (10, 11, 12, 0):
        print(f"call {call} unit {u:3d}: recorded hidden max {rec[:, u].max():.3f}; try1 pre max {d['pre'][:, u].max():+.3f}")
for u in (10, 11, 12):
    print(f"unit {u}: 7.weight row L2 {np.linalg.norm(w['7.weight'][u]):.3f}, 7.bias {w['7.bias'][u]:+.4f}, 9.weight column {np.round(w['9.weight'][:, u], 3)}")
print(f"unit 139: 7.bias {w['7.bias'][139]:+.4f}, 9.weight column {np.round(w['9.weight'][:, 139], 3)}")
allp = np.concatenate([load_call_data(c)["pre"][:, 139] for c in (0, 1)])
q = np.quantile(allp, [0.5, 0.9, 0.99, 0.999])
print(f"pre139 over all valid rows of both calls: median {q[0]:.2f}, q90 {q[1]:.2f}, q99 {q[2]:.2f}, q99.9 {q[3]:.2f}, max {allp.max():.2f}")
print("sorted top values:", np.round(np.sort(allp)[-16:][::-1], 2))
