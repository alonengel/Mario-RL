"""Stuck-unit activations by situation, and Q decomposition in stuck states.
Usage: python work/analysis/stuck/s04_units.py
Situations (call 0, using the state table):
  P2TOP   : x 609-635, feet 54-57 (standing on pipe-2 top), qmax<5
  P2TOP_AIR: x 609-640, airborne (jumping above pipe 2 top), qmax<5
  GAP23   : x 640-718 on ground, qmax<5 (ground between pipes 2 and 3)
  P3BASE  : x 719-723 on ground (pipe-3 base), any q
  P4BASE  : x 880-899 on ground (pipe-4 base)
  EDGE812 : x 809-830 on ground at left edge region
  GAP12   : x 483-594 qmax<8 (between pipe 1 and 2 after being blocked by pipe 2)
  P2BASE  : x 590-595 on ground
  NORMAL  : qmax > 50
  MID     : 5 <= qmax <= 50
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
w = base()
W9, b9 = w["9.weight"].astype(np.float64), w["9.bias"].astype(np.float64)
H = tr["hidden"].astype(np.float64)
q = tr["q"].astype(np.float64)
qmax = q.max(1)
xb = tr["x_before"]
feet = z["mario_row_bottom"]
og = z["on_ground"].astype(bool)
air = z["airborne"].astype(bool)
sit = {
    "P2TOP": (xb >= 609) & (xb <= 635) & (feet >= 54) & (feet <= 57) & (qmax < 5),
    "P2TOP_AIR": (xb >= 609) & (xb <= 640) & air & (feet < 54) & (qmax < 5),
    "GAP23": (xb >= 640) & (xb <= 718) & og & (qmax < 5),
    "P3BASE": (xb >= 719) & (xb <= 723) & og & (feet >= 70),
    "P4BASE": (xb >= 880) & (xb <= 899) & og & (feet >= 70),
    "EDGE812": (xb >= 809) & (xb <= 830) & og & (z["mario_screen_x"] <= 20),
    "GAP12": (xb >= 483) & (xb <= 589) & (qmax < 8),
    "P2BASE": (xb >= 590) & (xb <= 595) & og & (feet >= 70),
    "NORMAL": qmax > 50,
    "MID": (qmax >= 5) & (qmax <= 50),
}
units = [349, 322, 367, 379, 432, 137, 463, 148, 446, 244]
print("mean activation by situation (n rows):")
print(f"{'sit':10s} {'n':>5s} {'qmax':>6s} " + " ".join(f"{u:>6d}" for u in units))
for k, m in sit.items():
    print(f"{k:10s} {m.sum():5d} {qmax[m].mean():6.2f} " + " ".join(f"{H[m, u].mean():6.2f}" for u in units))
# P2TOP split by qmax for reference, and NORMAL percentiles of 349
for u in [349, 322, 367, 379]:
    hn = H[qmax > 5, u]
    print(f"unit {u}: rows qmax>5: frac>1 {np.mean(hn > 1):.3f} frac>3 {np.mean(hn > 3):.3f} frac>6 {np.mean(hn > 6):.3f} p99 {np.percentile(hn, 99):.2f} max {hn.max():.2f}")
# Q decomposition per situation: centred Q per action = sum_h H*Wc + bc. Split into: stuck units set, value units, rest
Wc = W9 - W9.mean(0, keepdims=True)
bc = b9 - b9.mean()
groups = {"349": [349], "stuck(322,367,379,432)": [322, 367, 379, 432], "pro-RAB(148,446,137,463)": [148, 446, 137, 463]}
allg = sum(groups.values(), [])
rest = [u for u in range(512) if u not in allg]
print("\ncentred Q contributions by situation (actions: " + " ".join(NAMES) + ")")
for k in ["P2TOP", "P2TOP_AIR", "GAP23", "P3BASE", "P4BASE", "EDGE812", "GAP12", "NORMAL"]:
    m = sit[k]
    print(f"--- {k} (n {m.sum()}) mean centred Q: {(H[m] @ Wc.T + bc).mean(0)}")
    for g, us in groups.items():
        print(f"    {g:26s} {(H[m][:, us] @ Wc[:, us].T).mean(0)}")
    print(f"    {'rest':26s} {(H[m][:, rest] @ Wc[:, rest].T).mean(0)}")
    print(f"    {'bias':26s} {bc}")
    gr = q[m].argmax(1)
    print("    greedy:", {NAMES[a]: int(c) for a, c in enumerate(np.bincount(gr, minlength=12)) if c})
# 9.weight columns of key units
print("\n9.weight columns (raw) of key units:")
for u in units:
    print(f"  {u:3d}: {W9[:, u]}  | centred RAB {Wc[4, u]:.3f} RB {Wc[3, u]:.3f} RA {Wc[2, u]:.3f} LAB {Wc[9, u]:.3f} A {Wc[5, u]:.3f} up {Wc[11, u]:.3f}")
print("7.weight row L2 / 7.bias of key units:")
W7, b7 = w["7.weight"], w["7.bias"]
for u in units:
    print(f"  {u:3d}: L2 {np.linalg.norm(W7[u]):.2f} bias {b7[u]:.3f}")
