"""Verify an E-STAY edit file: activation of the new unit D and the greedy action distribution per situation,
base vs edited.  python verify_stay.py EDIT_NPZ D"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
F = fz["feat"].astype(np.float32)
exact = fz["exact"]
x, q, rnd = t["x_before"], t["q"], t["random"]
h = ph["h"]
base = dict(np.load(ROOT / "base.npz"))
ed = dict(np.load(ROOT / sys.argv[1]))
D = int(sys.argv[2])


def run(w):
    Hh = np.maximum(F @ w["7.weight"].T + w["7.bias"], 0)
    return Hh, Hh @ w["9.weight"].T + w["9.bias"]


H0, q0 = run(base)
H1, q1 = run(ed)
nd = H1[:, D]
regions = {
    "BASE3 (x717-723,h<4)": (x >= 717) & (x <= 723) & (h < 4),
    "TOP2 (x609-614)": (x >= 609) & (x <= 614),
    "BASE2 (x590-595)": (x >= 590) & (x <= 595),
    "stuck 3-4 (x800-899,maxQ<10)": (x >= 800) & (x <= 899) & (q.max(1) < 10),
    "BASE4 (x893-899)": (x >= 893) & (x <= 899),
    "normal (maxQ>20)": q.max(1) > 20,
}
for name, m in regions.items():
    mm = m & exact & ~rnd
    a0 = np.bincount(q0[mm].argmax(1), minlength=12)
    a1 = np.bincount(q1[mm].argmax(1), minlength=12)
    top0 = ", ".join(f"{SHORT[k]}:{a0[k]}" for k in np.argsort(-a0)[:4] if a0[k])
    top1 = ", ".join(f"{SHORT[k]}:{a1[k]}" for k in np.argsort(-a1)[:4] if a1[k])
    v = nd[mm]
    print(f"{name:30s} n={mm.sum():5d} new unit act: frac>0 {np.mean(v > 0):.2f} p5 {np.percentile(v, 5):5.2f} p50 {np.percentile(v, 50):5.2f} max {v.max():5.2f}")
    print(f"      base greedy: {top0}\n      edit greedy: {top1}")
