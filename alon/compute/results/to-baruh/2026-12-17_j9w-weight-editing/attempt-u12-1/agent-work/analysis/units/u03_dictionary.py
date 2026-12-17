"""Dictionary of the trained (active) Linear-7 units, call 0, offline.

For each unit with 7.weight row L2 > 2 (all 67 active units):
  activation statistics overall and by situation (Q level, x region, vertical state, horizontal motion, left edge,
  enemy ahead), the 7x7 spatial pattern of its input (variance share of each grid cell in the pre-activation, and
  the mean signed contribution of each cell when the unit is active), and its centred 9.weight column.
Usage: python work/analysis/units/u03_dictionary.py
Writes work/analysis/units/dictionary.npz (arrays used by later scripts) and units_dictionary.txt (full text).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, NAMES  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=220)
res, tr = load_call(0)
w = base()
W7, b7, W9, b9 = w["7.weight"], w["7.bias"], w["9.weight"], w["9.bias"]
H = tr["hidden"].astype(np.float32)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
C = np.load(HERE / "cache_000.npz")
G = np.load(HERE / "unit_groups.npz")
units = G["trained"]
U = len(units)
n = len(H)
qmax = tr["q"].max(1)
xb = tr["x_before"]

# ---------------- situations ----------------
dxp = z["dx_prev"]
dy = z["dy"]
S = {}
S["all"] = np.ones(n, bool)
S["stuck(q<5)"] = qmax < 5
S["mid(5-50)"] = (qmax >= 5) & (qmax <= 50)
S["normal(q>50)"] = qmax > 50
for lo, hi, nm in ((0, 200, "x<200"), (200, 330, "x200-330 goomba1"), (330, 600, "x330-600 pipes1-2"),
                   (600, 640, "x600-640 pipe2 top"), (640, 740, "x640-740 p2-p3"), (740, 920, "x740-920 p3-p4"),
                   (920, 9999, "x>=920")):
    S[nm] = (xb >= lo) & (xb < hi)
S["on_ground"] = z["on_ground"]
S["ascending"] = z["ascending"]
S["apex(air,dy=0)"] = z["airborne"] & (np.nan_to_num(dy, nan=9) == 0)
S["descending"] = z["descending"]
S["moving right"] = np.nan_to_num(dxp, nan=0) > 0
S["blocked"] = z["blocked"]
S["still(dx=0)"] = (np.nan_to_num(dxp, nan=1) == 0) & ~z["blocked"]
S["moving left"] = np.nan_to_num(dxp, nan=0) < 0
S["left edge"] = z["at_left_edge"]
S["not left edge"] = ~z["at_left_edge"]
S["enemy ahead<=15col"] = np.nan_to_num(E["e_ahead_dcol"], nan=99) <= 15
S["enemy ahead<=8col"] = np.nan_to_num(E["e_ahead_dcol"], nan=99) <= 8
S["no enemy<=25col"] = (np.nan_to_num(np.abs(E["e_dcol"]), nan=99) > 25)
S["normal&ground&moving"] = (qmax > 50) & z["on_ground"] & S["moving right"]
S["can_jump"] = z["can_jump"]
S["landing"] = z["landing"]
S["ground&A held prev"] = z["on_ground"] & (z["a_held_prev"] == 1)
sit_names = list(S)
print("situation sizes:", {k: int(v.sum()) for k, v in S.items()})

# ---------------- activation stats ----------------
Hu = H[:, units]
stats = {}
act_frac = (Hu > 0).mean(0)
mean_all = Hu.mean(0)
p90 = np.percentile(Hu, 90, axis=0)
mx = Hu.max(0)
mean_act_when_on = np.array([Hu[Hu[:, k] > 0, k].mean() if (Hu[:, k] > 0).any() else 0 for k in range(U)])
sit_mean = np.array([[Hu[S[s], k].mean() if S[s].any() else np.nan for s in sit_names] for k in range(U)])
sit_frac = np.array([[(Hu[S[s], k] > 0).mean() if S[s].any() else np.nan for s in sit_names] for k in range(U)])

# ---------------- 9.weight columns ----------------
W9c = W9 - W9.mean(0, keepdims=True)
Acts = np.array([2, 4, 5, 7, 9])
nonA = np.array([0, 1, 3, 6, 8, 10, 11])
contr = {
    "A-nonA": W9c[Acts].mean(0) - W9c[nonA].mean(0),
    "R-L": W9c[[1, 2, 3, 4]].mean(0) - W9c[[6, 7, 8, 9]].mean(0),
    "RAB-RB": W9c[4] - W9c[3],
    "RAB-up": W9c[4] - W9c[11],
    "RB-A": W9c[3] - W9c[5],
}

# ---------------- spatial maps (valid rows only) ----------------
rows = C["rows"]
feat = C["feat"].astype(np.float32).reshape(len(rows), 64, 49)
fc = np.ascontiguousarray(feat.transpose(2, 0, 1))          # (49, n, 64)
del feat
Wc = W7[units].reshape(U, 64, 49).transpose(2, 1, 0)       # (49, 64, U)
Sc = np.matmul(fc, Wc)                                      # (49, n, U): contribution of each cell
del fc
pre = Sc.sum(0) + b7[units][None, :]
chk = np.abs(pre - C["pre"][:, units]).max()
print("pre-activation reconstruction max err (float16 features):", round(float(chk), 4))
var_share = np.zeros((U, 49))
mean_on = np.zeros((U, 49))
for k in range(U):
    p = pre[:, k]
    pc = p - p.mean()
    v = (pc ** 2).mean()
    s = Sc[:, :, k]
    var_share[k] = ((s - s.mean(1, keepdims=True)) * pc[None, :]).mean(1) / max(v, 1e-9)
    on = p > 0
    mean_on[k] = s[:, on].mean(1) if on.any() else 0
# summary: centre of mass of positive variance share, top cells
rr, cc = np.divmod(np.arange(49), 7)


def where(vs):
    pos = np.maximum(vs, 0)
    if pos.sum() == 0:
        return np.nan, np.nan
    return (pos * rr).sum() / pos.sum(), (pos * cc).sum() / pos.sum()


lines = []
P = lines.append
P("Dictionary of the 67 trained (active) Linear-7 units, call 0 (13143 decisions).")
P("Grid cell (r, c) of the 7x7 conv map sees picture rows 8r..8r+35 and columns 8c..8c+35 (centre 8r+17.5, 8c+17.5).")
P("Mario: running -> picture col ~39 (grid col 2-3), at the left edge -> col ~2 (grid col 0); feet on ground row 72 (grid rows 5-6),")
P("on pipe-2 top row 56 (grid rows 4-6).")
P("9.weight column is centred over the 12 actions (only differences matter). Order: " + " ".join(NAMES))
P("")
for k, u in enumerate(units):
    P(f"=== unit {u}: row L2 {G['r7'][u]:.2f} bias {b7[u]:+.3f} | active {act_frac[k]:.1%} of rows, mean {mean_all[k]:.2f}, "
      f"mean when active {mean_act_when_on[k]:.2f}, p90 {p90[k]:.2f}, max {mx[k]:.1f}")
    P("  mean activation by situation (fraction active):")
    seg = []
    for j, s in enumerate(sit_names):
        seg.append(f"{s} {sit_mean[k, j]:.2f} ({sit_frac[k, j]:.0%})")
    for a in range(0, len(seg), 4):
        P("    " + " | ".join(seg[a:a + 4]))
    P("  9.weight centred: " + " ".join(f"{NAMES[a]} {W9c[a, u]:+.2f}" for a in range(12)) +
      f"  | shared (mean) {W9[:, u].mean():+.3f}")
    P("  contrasts: " + " ".join(f"{nm} {v[u]:+.2f}" for nm, v in contr.items()))
    r_, c_ = where(var_share[k])
    top = np.argsort(-var_share[k])[:4]
    P(f"  spatial: variance-share centre row {r_:.1f} col {c_:.1f}; top cells " +
      ", ".join(f"({t // 7},{t % 7}) {var_share[k, t]:.2f}" for t in top))
    P("  variance share map (x100)                 | mean contribution when active")
    for r in range(7):
        P("    " + " ".join(f"{100 * var_share[k, r * 7 + c]:5.0f}" for c in range(7)) + "     | " +
          " ".join(f"{mean_on[k, r * 7 + c]:6.2f}" for c in range(7)))
(HERE / "units_dictionary.txt").write_text("\n".join(lines), encoding="utf-8")
np.savez(HERE / "dictionary.npz", units=units, sit_names=np.array(sit_names), sit_mean=sit_mean, sit_frac=sit_frac,
         act_frac=act_frac, mean_all=mean_all, mean_on=mean_act_when_on, p90=p90, mx=mx, var_share=var_share,
         mean_on_map=mean_on, W9c=W9c[:, units], **{f"contr_{k}": v[units] for k, v in contr.items()})
print("wrote units_dictionary.txt and dictionary.npz")

# compact table
print("\nunit  L2   act%  mean | stuck  mid  normal | ground asc  apex desc | mov blk still left | edge !edge enemy<=15 | "
      "var-centre(r,c) | top centred W9 (+) / (-)")
idx = {s: j for j, s in enumerate(sit_names)}
order = np.argsort(-G["spread"][units])
for k in order:
    u = units[k]
    m = sit_mean[k]
    r_, c_ = where(var_share[k])
    col = W9c[:, u]
    pos = np.argsort(-col)[:2]
    neg = np.argsort(col)[:2]
    print(f"{u:4d} {G['r7'][u]:4.1f} {100 * act_frac[k]:5.1f} {mean_all[k]:5.2f} | "
          f"{m[idx['stuck(q<5)']]:5.2f} {m[idx['mid(5-50)']]:5.2f} {m[idx['normal(q>50)']]:5.2f} | "
          f"{m[idx['on_ground']]:5.2f} {m[idx['ascending']]:5.2f} {m[idx['apex(air,dy=0)']]:5.2f} {m[idx['descending']]:5.2f} | "
          f"{m[idx['moving right']]:5.2f} {m[idx['blocked']]:5.2f} {m[idx['still(dx=0)']]:5.2f} {m[idx['moving left']]:5.2f} | "
          f"{m[idx['left edge']]:5.2f} {m[idx['not left edge']]:5.2f} {m[idx['enemy ahead<=15col']]:5.2f} | "
          f"({r_:.1f},{c_:.1f}) | " + " ".join(f"{NAMES[a]}{col[a]:+.2f}" for a in pos) + " / " +
          " ".join(f"{NAMES[a]}{col[a]:+.2f}" for a in neg))
