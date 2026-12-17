"""Walking-animation poses while Mario pushes against a pipe at a base (E1 wait), call 1.
Base-wait rows: on ground, x at the base (722 or 898 or 594), previous action R+A, x unchanged.
Groups the rows by the exact pixel pattern of the Mario window (rows 50..76, cols col-6..col+6) of the newest picture,
and prints per pose: count, mean of key hidden units, mean Q gap R - R+A and max non-R+A - R+A (try1).
Also lists the pre-activations of a few units per pose (from forward with try1).
Usage: python p14_pose.py CALL BASEX"""
import sys
import numpy as np
from pzc import load, HERE, SHORT, HOLDS_A

call, bx = int(sys.argv[1]), int(sys.argv[2])
res, tr, z = load(call)
c = np.load(HERE / f"cache_{call:03d}.npz")
pos = {r: k for k, r in enumerate(c["rows"])}
n = len(tr["episode"])
sel = []
for i in range(1, n):
    if tr["episode"][i] != tr["episode"][i - 1] or i not in pos:
        continue
    if tr["x_before"][i] == bx and tr["x_before"][i - 1] == bx and tr["action"][i - 1] == 2 and z["on_ground"][i] \
            and z["mario_row_bottom"][i] >= 70:
        sel.append(i)
print(f"call {call} base x {bx}: {len(sel)} wait rows")
keys = {}
for i in sel:
    col = int(round(z["mario_col_pred"][i]))
    w = tr["picture"][i][50:77, col - 6:col + 7]
    k = w.tobytes()
    keys.setdefault(k, []).append(i)
groups = sorted(keys.values(), key=len, reverse=True)
U = [367, 349, 322, 379, 432, 463, 137, 244, 335, 129, 148, 446]
print("pose  n   episodes        | " + " ".join(f"u{u:>4d}" for u in U) + " | Q(R)-Q(RA)  maxOther-Q(RA)")
for g_i, g in enumerate(groups[:12]):
    ks = [pos[i] for i in g]
    H = c["H_try1"][ks].astype(np.float32)
    Q = c["Q_try1"][ks].astype(np.float64)
    other = Q.copy()
    other[:, 2] = -1e9
    eps = sorted(set(int(tr["episode"][i]) for i in g))
    print(f"{g_i:3d} {len(g):4d}  {str(eps)[:16]:16s}| " + " ".join(f"{H[:, u].mean():5.1f}" for u in U)
          + f" | {np.mean(Q[:, 1] - Q[:, 2]):+6.2f}      {np.mean(other.max(1) - Q[:, 2]):+6.2f}")
# picture of the poses
from pzc import montage, write_png
ims = []
for g in groups[:6]:
    i = g[0]
    col = int(round(z["mario_col_pred"][i]))
    ims.append(tr["picture"][i][48:78, col - 8:col + 9])
write_png(HERE / "img" / f"poses_c{call}_x{bx}.png", montage(ims, cols=6, scale=8, fill=255))
