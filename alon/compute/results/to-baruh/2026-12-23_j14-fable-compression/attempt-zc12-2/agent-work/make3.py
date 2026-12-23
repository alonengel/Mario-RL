"""Network 3: place-keyed jump zones for scroll 0 .. 2104 (all places recorded in calls 0 and 1)."""
import sys

import numpy as np

sys.path.insert(0, "work")
sys.path.insert(0, ".")
from build2 import NPC, build, check, ladders, make_cells
from placetab import load_calls, place_model

CALLS = [0, 1]
base_w = dict(np.load("base.npz"))
d = load_calls(CALLS)
mu = d["c"].mean(0)
V = np.linalg.svd(d["c"] - mu, full_matrices=False)[2][:NPC]
p = (d["c"] - mu) @ V.T
grid, base, D, cnt = place_model(CALLS)
SMAX = float(grid[cnt > 0].max())
np.savez("work/axes3.npz", mu=mu, V=V)

# Zones in scroll coordinates.  Mario x = scroll + 115 until the wall of pipe 3, + 119 after the standing jump there.
# A = hold right+A+B, N = right+B (broad cells), P = right+B (precise cells at boundaries that must be exact).
ZONES = [
    (0, 44, "A"),        # start screen = screen at pipe 4 (same code)
    (44, 100, "N"),
    (100, 113, "A"),     # x 215: 1-decision hop under the first "?" block (forced: same code as x 1760, see below)
    (113, 170, "N"),
    (170, 238, "A"),     # x 285: hop under the bricks over Goomba 1
    (238, 262, "N"),
    (262, 354, "A"),     # x 377: full jump over pipe 1
    (354, 428, "N"),
    (428, 568, "A"),     # x 543: full jump over pipe 2 that comes down on Goomba 2 (stomp)
    (568, 592, "N"),
    (592, 652, "X"),     # wall and top of pipe 3: three hand-placed cells, see CUSTOM below
    (652, 722, "A"),     # (hold of the jump from pipe 3 to the top of pipe 4)
    (722, 764, "N"),
    (764, 808, "A"),     # wall / top of pipe 4 (same code as the start screen); A is pressed in the air: no jump
    (808, 872, "N"),     # run off pipe 4, land x ~995
    (872, 896, "P"),     # x 991-1015: precise run cells (this place looks like x 1760, where A is pressed)
    (896, 945, "N"),
    (945, 1045, "A"),    # x 1064: jump over pit 1 (also a 1-decision jump clears it)
    (1045, 1153, "N"),
    (1153, 1241, "A"),   # x 1272: full jump over pit 2
    (1241, 1311, "N"),
    (1311, 1407, "A"),   # x 1430: full jump over Goombas 7, 8 and the brick at x 1504
    (1407, 1505, "N"),
    (1505, 1524, "A"),   # x 1624: 1-2-decision hop that comes down on the Koopa (stomp) before the "?" blocks
    (1524, 1641, "N"),
    (1641, 1665, "A"),   # x 1760: hop under the third "?" block over Goomba 9, comes down on Goomba 10
    (1665, 1795, "N"),
    (1795, 1881, "A"),   # x 1914: full jump over Goombas 11, 12, lands behind Goomba 14
    (1881, 1951, "N"),
    (1951, 2041, "A"),   # x 2070: full jump onto the top step of the first stairs
    (2041, 2071, "P"),   # release A in the air before landing on the top step
    (2071, SMAX, "A"),   # x 2190: jump from the top step over the gap; wall of the second stairs
]

lo = np.floor(p.min(0) * 2) / 2 - 1.5
hi = np.ceil(p.max(0) * 2) / 2 + 1.5
print("axis ranges:", np.round(p.min(0), 1), np.round(p.max(0), 1))
knots = ladders(lo, hi)
cells = make_cells(ZONES, grid, base, D, cnt, mu, V)
for c in cells:      # the hop at x 1760 must not be missed: its cells count double against the precise run cells
    if c["kind"] == "A" and 1641 <= c["s"] <= 1665:   # of the look-alike place x 991-1015
        c["w"] = -40.0

# ---- wall and top of pipe 3.  The code moves very slowly here (1 unit over 30 px), so scroll zones are useless.
# Two recorded mean codes (statistics of call 1):
#   WALL : Mario stands at the wall of pipe 3 (x 722, scroll 611-613)        -> hold A (standing jump up the wall)
#   TOP  : the last decision on top of the pipe (x 755-763, scroll ~641)      -> A (jump to pipe 4)
# u = position of the code on the line WALL -> TOP (0 at WALL, 0.92 at TOP).  Recorded: at the wall u = 0.00 +- 0.12,
# on top at x 741 u = 0.25 +- 0.19, at x 749 u = 0.51 +- 0.21, at x 757 u = 0.92 +- 0.18.
# One A cell covers the whole place; a band detector releases A for 0.235 < u < 0.695 (the middle of the line).
sw, cw, xw = d["s"], d["c"], d["x"]
from_call1 = d["game"] >= 1000
wall = from_call1 & (xw == 722) & (np.abs(sw - 612) < 1.6)
top = from_call1 & (xw >= 755) & (xw <= 763) & (sw > 605) & (sw < 650)
c_wall, c_top = cw[wall].mean(0), cw[top].mean(0)
c_mid = 0.5 * (c_wall + c_top)
line = c_top - c_wall
dist = float(np.linalg.norm(line))
print("pipe 3: rows wall", int(wall.sum()), "top", int(top.sum()), "distance wall-top", round(dist, 3))
cells.append({"code": c_mid, "w": -20.0, "rho2": 1.2, "s": 627.0, "kind": "A"})
BANDS = [{"origin": c_wall, "direction": line / dist, "t1": 0.235, "t2": 0.695, "delta": 0.03,
          "centre": c_mid, "r2": 1.2, "weight": 60.0}]
w, info = build(base_w, mu, V, knots, cells, bands=BANDS)
print(info)
np.savez("work/try3.npz", **w)
cal = np.load("work/scrollcal.npy")
s_all, got_all = check(w, info, ZONES, CALLS, cal)

# what the network does in the three situations at pipe 3 (recorded pictures of call 1)
def frac_a(code):
    h1 = np.maximum(code.astype(np.float32) @ w["1.weight"].T + w["1.bias"], 0)
    h2 = np.maximum(h1 @ w["3.weight"].T + w["3.bias"], 0)
    q = h2 @ w["5.weight"].T + w["5.bias"]
    return float((q.argmax(1) == 4).mean())
for name, lo, hi in (("x 731-737", 731, 737), ("x 738-744", 738, 744), ("x 745-752", 745, 752), ("x 755-763", 755, 763)):
    m = from_call1 & (xw >= lo) & (xw <= hi) & (sw > 605) & (sw < 650)
    print("on pipe 3,", name, "rows", int(m.sum()), "fraction A", round(frac_a(cw[m]), 2))
for s0 in (604, 609, 611, 612, 613):
    m = from_call1 & (xw == 722) & (np.abs(sw - s0) < 0.6)
    print("at the wall, scroll", s0, "rows", int(m.sum()), "fraction A", round(frac_a(cw[m]), 3))
bad = (s_all >= 808) & (s_all < 945) & (got_all == "A")
print("A inside the run zone 808-945 at scroll:", np.round(np.sort(s_all[bad])).astype(int).tolist())
for lo, hi in ((572, 580), (580, 588), (588, 596), (596, 604)):
    m = (sw >= lo) & (sw < hi) & (xw < 722)
    print("approach, scroll", lo, hi, "rows", int(m.sum()), "fraction A", round(frac_a(cw[m]), 2))

# every recorded decision inside a run zone (more than 3 px from its ends) where the network says A
zs = [z for z in ZONES if z[2] in ("N", "P")]
out = []
for a, b, kind in zs:
    m = (s_all >= a + 3) & (s_all < b - 3) & (got_all == "A")
    out += np.round(s_all[m]).astype(int).tolist()
print("A deep inside run zones at scroll:", sorted(out))
