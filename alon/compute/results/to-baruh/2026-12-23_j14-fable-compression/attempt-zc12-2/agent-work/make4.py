"""Network 4: place-keyed jump zones for the whole level (scroll 0 .. 2980, recorded in calls 0-2)."""
import sys

import numpy as np

sys.path.insert(0, "work")
sys.path.insert(0, ".")
from build2 import NPC, build, check, ladders, make_cells
from placetab import interp, load_calls, place_model

CALLS = [0, 1, 2]
base_w = dict(np.load("base.npz"))
d = load_calls(CALLS)
mu = d["c"].mean(0)
V = np.linalg.svd(d["c"] - mu, full_matrices=False)[2][:NPC]
p = (d["c"] - mu) @ V.T
grid, base, D, cnt = place_model(CALLS)
SMAX = float(grid[cnt > 0].max())
np.savez("work/axes4.npz", mu=mu, V=V)

# Zones in scroll coordinates.  Mario x = scroll + 115 until the wall of pipe 3, + 120 after the standing jump there.
# A = precise "hold A" cells (the zone start is a take-off line), H = coarse "hold A" cells (inside of a hold),
# N = broad run cells, P = precise run cells, X = no cells (hand-placed below).
ZONES = [
    (0, 44, "A"),        # start screen = screen at pipe 4 (same code)
    (44, 170, "N"),      # (x 223-235 looks like x 1773, see below: there a harmless hop under the first "?" block)
    (170, 196, "A"),     # x 285: hop under the bricks over Goomba 1 (the bricks end the jump whatever the hold)
    (196, 262, "N"),
    (262, 282, "A"), (282, 354, "H"),      # x 377: full jump over pipe 1
    (354, 428, "N"),
    (428, 446, "A"), (446, 540, "H"),      # x 543: full jump over pipe 2 that comes down on Goomba 2
    (540, 548, "N"),
    (548, 592, "P"),     # precise run cells: this place looks like the gap between the stairs (scroll 2092-2124)
    (592, 640, "X"),     # wall and top of pipe 3: one A cell + a release band (below)
    (640, 722, "H"),     # hold of the jump from pipe 3 to the top of pipe 4
    (722, 764, "N"),
    (764, 808, "A"),     # wall / top of pipe 4 (A is pressed in the air: no jump on top)
    (808, 872, "N"),     # run off pipe 4, land x ~995
    (872, 904, "P"),     # x 992-1024: precise run cells (this place looks like x 1773, where A is pressed)
    (904, 944, "N"),
    (944, 962, "A"), (962, 1045, "H"),     # x 1064: jump over pit 1
    (1045, 1152, "N"),
    (1152, 1170, "A"), (1170, 1241, "H"),  # x 1272: full jump over pit 2
    (1241, 1310, "N"),
    (1310, 1328, "A"), (1328, 1407, "H"),  # x 1430: full jump over Goombas 7, 8 and the brick at x 1504
    (1407, 1505, "N"),
    (1505, 1517, "A"),   # x 1625: 1-decision hop over the Koopa (longer hops hit the side of the "?" block)
    (1517, 1652, "N"),
    (1652, 1672, "A"),   # x 1772: hop under the third "?" block over Goomba 9, down on Goomba 10
    (1672, 1794, "N"),
    (1794, 1812, "A"), (1812, 1881, "H"),  # x 1914: full jump over Goombas 11, 12, lands behind Goomba 14
    (1881, 1991, "N"),   # land x 2070-2082, run
    (1991, 2009, "A"), (2009, 2085, "H"),  # x 2111: one full jump over the first stairs and the gap onto the top
    (2085, 2125, "A"),                     # step of the second stairs; A stays held (also for a Mario in the gap)
    (2125, 2160, "N"),   # down the second stairs
    (2160, 2178, "A"), (2178, 2264, "H"),  # x 2280: full jump from the foot of stairs 2 onto the top of stairs 3
    (2264, 2302, "P"),   # release A in the air
    (2302, 2320, "A"),   # x 2422: hop from the top of stairs 3 over the pit onto stairs 4
    (2320, 2432, "N"),   # down stairs 4
    (2432, 2450, "A"), (2450, 2520, "H"),  # x 2552: full jump over pipe 5
    (2520, 2606, "N"),
    (2606, 2626, "A"),   # x 2726: hop over Goomba 15, down on Goomba 16
    (2626, 2700, "N"),
    (2700, 2718, "A"), (2718, SMAX, "H"),  # x 2820: jump over pipe 6 onto the last stairs; from here A is always
                                           # held: at every wall Mario jumps when a random action releases A
]

lo = np.floor(p.min(0) * 2) / 2 - 1.5
hi = np.ceil(p.max(0) * 2) / 2 + 1.5
print("axis ranges:", np.round(p.min(0), 1), np.round(p.max(0), 1))
knots = ladders(lo, hi)
import build2
cells = make_cells(ZONES, grid, base, D, cnt, mu, V)
# The hop at x 1772 must not be missed, and its look-alike place x 992-1024 must stay "run":
# the hop cells are bigger and count double, so do the precise run cells of the look-alike.
build2.STACK = 1.0
hop = make_cells([(1517, 1652, "X"), (1652, 1672, "A"), (1672, 1794, "X")], grid, base, D, cnt, mu, V)
build2.STACK = 1.4
cells = [c for c in cells if not (c["kind"] == "A" and 1652 <= c["s"] <= 1672)]
for c in hop:
    c["w"], c["rho2"] = -40.0, 2.0
cells += hop
for c in cells:
    if c["kind"] == "P" and 872 <= c["s"] <= 904:
        c["w"] = 40.0
    if c["kind"] == "A" and 2606 <= c["s"] <= 2626:   # a "?" block blinks here and only one game was recorded:
        c["rho2"] = 3.0                               # bigger cells for the hop over Goomba 15

# ---- wall and top of pipe 3 (the code moves 1 unit in 30 px there): one A cell for the whole place and a band
# detector on the line from the recorded code "standing at the wall" (u = 0) to "last decision on the pipe" (u = L):
# A is released for 0.255 L < u < 0.755 L.
sw, cw, xw = d["s"], d["c"], d["x"]
later = d["game"] >= 1000
wall = later & (xw == 722) & (np.abs(sw - 612) < 1.6)
top = later & (xw >= 755) & (xw <= 763) & (sw > 605) & (sw < 650)
c_wall, c_top = cw[wall].mean(0), cw[top].mean(0)
c_mid = 0.5 * (c_wall + c_top)
line = c_top - c_wall
dist = float(np.linalg.norm(line))
print("pipe 3: rows wall", int(wall.sum()), "top", int(top.sum()), "distance wall-top", round(dist, 3))
cells.append({"code": c_mid, "w": -20.0, "rho2": 1.2, "s": 627.0, "kind": "A"})
BANDS = [{"origin": c_wall, "direction": line / dist, "t1": 0.255 * dist, "t2": 0.755 * dist, "delta": 0.03,
          "centre": c_mid, "r2": 1.2, "weight": 60.0}]

w, info = build(base_w, mu, V, knots, cells, bands=BANDS, dither_units=8)
print(info)
np.savez("work/try4.npz", **w)
cal = np.load("work/scrollcal.npy")
s_all, got_all = check(w, info, ZONES, CALLS, cal)


def frac_a(code):
    h1 = np.maximum(code.astype(np.float32) @ w["1.weight"].T + w["1.bias"], 0)
    h2 = np.maximum(h1 @ w["3.weight"].T + w["3.bias"], 0)
    q = h2 @ w["5.weight"].T + w["5.bias"]
    return float((q.argmax(1) == 4).mean())


for name, lo_, hi_ in (("x 731-737", 731, 737), ("x 738-744", 738, 744), ("x 745-752", 745, 752), ("x 755-763", 755, 763)):
    m = later & (xw >= lo_) & (xw <= hi_) & (sw > 605) & (sw < 650)
    print("on pipe 3,", name, "rows", int(m.sum()), "fraction A", round(frac_a(cw[m]), 2))
for s0 in (604, 609, 611, 612, 613):
    m = later & (xw == 722) & (np.abs(sw - s0) < 0.6)
    print("at the wall, scroll", s0, "rows", int(m.sum()), "fraction A", round(frac_a(cw[m]), 3))
for a_, b_ in ((640, 646), (646, 652), (652, 660), (660, 670)):
    m = (sw >= a_) & (sw < b_) & (xw > 740) & (xw < 800)
    print("after the take-off, scroll", a_, b_, "rows", int(m.sum()), "fraction A", round(frac_a(cw[m]), 2))
for a_, b_ in ((96, 104), (104, 108), (108, 112), (112, 116), (116, 120), (120, 128), (872, 888), (888, 904), (1652, 1660), (1660, 1672)):
    m = (sw >= a_) & (sw < b_)
    print("   scroll", a_, b_, "rows", int(m.sum()), "fraction A", round(frac_a(cw[m]), 2))

# recorded decisions deep inside a run zone where the network says A: count per 20 px of scroll
out = []
for a_, b_, kind in ZONES:
    if kind in ("N", "P"):
        m = (s_all >= a_ + 3) & (s_all < b_ - 3) & (got_all == "A")
        out += (np.floor(s_all[m] / 20) * 20).astype(int).tolist()
vals, cts = np.unique(out, return_counts=True)
print("A deep inside run zones (scroll bin: rows):", dict(zip(vals.tolist(), cts.tolist())))

# look-alike places: for every A/H zone, table points of run zones closer than 1.3 (bright blink state)
ok = cnt > 0
g, T = grid[ok], base[ok]
kind_of = np.array(["?"] * len(g))
for a_, b_, kind in ZONES:
    kind_of[(g >= a_) & (g < b_)] = kind
isA = np.isin(kind_of, ["A", "H"])
Dm = np.sqrt(((T[isA][:, None, :] - T[~isA][None, :, :]) ** 2).sum(-1))
far = np.abs(g[isA][:, None] - g[~isA][None, :]) > 60
Dm = np.where(far, Dm, 9e9)
pairs = [(int(g[isA][i]), int(g[~isA][Dm[i].argmin()]), round(float(Dm[i].min()), 2)) for i in range(isA.sum()) if Dm[i].min() < 1.3]
print("A places with a run look-alike closer than 1.0 (scroll A, scroll run, distance):", [q for q in pairs if q[2] < 1.0])
