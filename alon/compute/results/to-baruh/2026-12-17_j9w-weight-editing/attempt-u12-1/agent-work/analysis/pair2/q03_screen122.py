"""Unit 122 at the post-pit-2 pair: is its response tied to the Goomba's distance from Mario (dc1) or to the Goomba's
position on the screen? For every row of calls 0-5 at x 1440-1530 in an arrival game with a detected Goomba ahead,
print Mario's screen x (state table), the screen x of Goomba 1 (level centre - camera), dc1, pre122, the try4 greedy
and a_pref. Also the same for the first Goomba (x 180-300) for comparison.
Output: out_q03_screen122.txt"""
import numpy as np

from q00_lib import HERE, load, SH, apref, vstate, CALLS

lines = []


def P(s=""):
    print(s)
    lines.append(s)


rows_all = []
for call in CALLS:
    d = load(call)
    q4 = d["Q4"].astype(np.float64)
    g4 = q4.argmax(1)
    ap = apref(q4)
    pre = d["pre4"]
    cam = d["s_camera_x"]
    msx = d["s_mario_screen_x"]
    for k in np.flatnonzero((d["x_before"] >= 1440) & (d["x_before"] <= 1530) & np.isfinite(d["dc1"])
                            & (d["ep_max"] >= 1440)):
        x = int(d["x_before"][k])
        gsx = x + 8 + d["dc1"][k] - cam[k]
        rows_all.append((call, int(d["episode"][k]), int(d["step"][k]), x, int(msx[k]), float(d["dc1"][k]), float(gsx),
                         float(pre[k, 122]), SH[g4[k]], float(ap[k]), vstate(d, k), int(d["s_a_held_prev"][k]),
                         SH[d["action"][k]] + ("*" if d["random"][k] else "")))
P("PAIR zone rows (x 1440-1530, Goomba detected): call ep step x | Mario screen x | dc1 | Goomba-1 screen centre x | "
  "pre122 | try4 greedy | a_pref | state Aprev | recorded")
for r in rows_all:
    P(f"c{r[0]} e{r[1]:2d} s{r[2]:3d} x{r[3]:5d} | msx {r[4]:4d} | dc1 {r[5]:6.1f} | g1sx {r[6]:6.1f} | p122 {r[7]:6.1f} | "
      f"{r[8]:>3s} {r[9]:+6.2f} | {r[10]} {r[11]:2d} | {r[12]}")
A = np.array([(r[4], r[5], r[6], r[7]) for r in rows_all], dtype=float)
gnd = np.array([r[10] == "G" for r in rows_all])
P("\nGround rows only, binned by dc1: n, pre122 median / min / max; Spearman-like check of the Goomba screen x")
for lo, hi in ((20, 30), (30, 40), (40, 50), (50, 60), (60, 75)):
    m = gnd & (A[:, 1] >= lo) & (A[:, 1] < hi)
    if m.any():
        P(f"  dc1 {lo}-{hi}: n {m.sum():3d}  pre122 med {np.median(A[m, 3]):6.1f} min {A[m, 3].min():6.1f} "
          f"max {A[m, 3].max():6.1f} | Mario screen x {A[m, 0].min():.0f}-{A[m, 0].max():.0f} | "
          f"Goomba screen x {A[m, 2].min():.0f}-{A[m, 2].max():.0f}")
P("\nGround rows, binned by the Goomba-1 SCREEN x (centre, screen px):")
for lo in range(120, 240, 10):
    m = gnd & (A[:, 2] >= lo) & (A[:, 2] < lo + 10)
    if m.any():
        P(f"  g1 screen x {lo}-{lo + 10}: n {m.sum():3d}  pre122 med {np.median(A[m, 3]):6.1f} min {A[m, 3].min():6.1f} "
          f"max {A[m, 3].max():6.1f} | dc1 {A[m, 1].min():.0f}-{A[m, 1].max():.0f} | Mario screen x "
          f"{A[m, 0].min():.0f}-{A[m, 0].max():.0f}")
(HERE / "out_q03_screen122.txt").write_text("\n".join(lines), encoding="utf-8")
