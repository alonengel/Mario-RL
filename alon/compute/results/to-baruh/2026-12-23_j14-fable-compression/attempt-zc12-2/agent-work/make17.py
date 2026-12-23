"""Network 17: place-keyed jump zones for the whole level (tables of network 11: recorded in calls 0-9)."""
import sys

import numpy as np

sys.path.insert(0, "work")
sys.path.insert(0, ".")
from build2 import NPC, build, check, ladders, make_cells
from placetab import interp, load_calls, place_model

CALLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]      # the tables of network 11 (played in trial 11), on purpose unchanged
base_w = dict(np.load("base.npz"))
d = load_calls(CALLS)
mu = d["c"].mean(0)
V = np.linalg.svd(d["c"] - mu, full_matrices=False)[2][:NPC]
p = (d["c"] - mu) @ V.T
grid, base, D, cnt = place_model(CALLS)
SMAX = float(grid[cnt > 0].max())
np.savez("work/axes17.npz", mu=mu, V=V)

# Zones in scroll coordinates.  Mario x = scroll + 115 until the wall of pipe 3, + 120 after the standing jump there.
# A = precise "hold A" cells (the zone start is a take-off line), H = coarse "hold A" cells (inside of a hold),
# N = broad run cells, P = precise run cells, X = no cells (hand-placed below).
ZONES = [
    (0, 44, "A"),        # start screen = screen at pipe 4 (same code)
    (44, 86, "N"),
    (86, 107, "P"),      # x 201-222: precise run cells: a hop that starts here hits the side of the first "?" block
    (107, 170, "N"),     # (x 223-235 looks like x 1776 in the bright blink state: a hop there is a clean head bump)
    (171.5, 192, "A"),   # x 288-299: hop under the bricks over Goomba 1, A for 1 or 2 decisions.
    (192, 262, "N"),     # Recorded over calls 3-12 (take-off x, A held): x 288-299 with 1 or 2 decisions: 266 hops,
                         # all clean; x 284-287: 30 of 30 were pushed back by the side of the first brick (x 320)
                         # and stood 8 px further right on the screen from then on (3 games of 30 in every call:
                         # their decisions fall on scroll 172.0).  Step 8 shortened the zone (no third A); that
                         # was not the cause - the take-off position is.  So the zone starts 1.5 px later.
    (262, 282, "A"), (282, 354, "H"),      # x 377: full jump over pipe 1
    (354, 428, "N"),
    (428, 446, "A"), (446, 540, "H"),      # x 543: full jump over pipe 2 that comes down on Goomba 2
    (540, 548, "N"),
    (548, 592, "P"),     # precise run cells: this place looks like the gap between the stairs (scroll 2092-2124)
    (592, 640, "X"),     # wall and top of pipe 3: one A cell + a release band (below)
    (640, 722, "H"),     # hold of the jump from pipe 3 to the top of pipe 4
    (722, 764, "N"),
    (764, 808, "A"),     # wall / top of pipe 4 (A is pressed in the air: no jump on top)
    (808, 896, "N"),     # run off pipe 4, land x ~995
    (896, 944, "A"),     # x 1010: jump over pit 1, A held 4-5 decisions (lands x 1130-1145).  This place has the
                         # same code as the hop of x 1776 (bright blink state), so it has to press A as well.
    (944, 960, "P"),     # x 1064-1080: one decision without A ...
    (960, 978, "A"), (978, 1045, "H"),     # ... so that a Mario who is still on the ground (he came through the
                                           # first zone in the air) takes off at x 1080-1092
    (1045, 1216, "N"),
    (1216, 1232, "P"),   # x 1335-1351: precise run cells
    (1232, 1246, "A"),   # pit 2 (x 1376-1424): a late hop with A for ONE decision instead of the full jump from
                         # x 1272, which needs A for 7 decisions (steps 4-9: 17 of 17 jumps that a random action
                         # cut to 3 decisions fell in; 2-3 Marios of 22 in every call).
                         # Two cells next to the boundary, as at the Koopa.  Checked on 275 recorded passes: A is
                         # given on scroll 1229.5-1245; every pass gets at least one decision; a first press on
                         # 1229.5-1233 gets two.  For a Mario at +119:
                         #   two decisions: take-off x 1348-1352, hop of 96 px, lands x 1444-1448
                         #   one decision : take-off x 1352-1364, hop of 72 px, lands x 1424-1436
                         # (at +125: 6 px later; the last possible take-off, x 1370, is still before the edge.)
                         # Both land before x 1455, the last take-off of the next jump that passes the block of
                         # x 1504 (recorded: x 1424-1455 clean, x 1460 pushed back).  The ground from pit 1 to pit 2
                         # is free: no enemy on the ground in 1187 recorded frames (the two Goombas of this place
                         # walk on the bricks above).
    (1246, 1307, "N"),
    (1307, 1328, "A"), (1328, 1407, "H"),  # full jump over Goombas 7, 8 and the block of x 1504, pressed at the
                         # decision of the landing behind pit 2 (x 1424-1438 at +119).  3 px earlier than before:
                         # in the trial of network 16 the Marios that landed on scroll 1305-1310 pressed one
                         # decision later, up to x 1454, 1 px before the last clean take-off (x 1455).
    (1407, 1470, "N"),
    (1470, 1486, "P"),   # x 1589-1605: precise run cells
    (1486, 1496, "A"),   # hop over the Koopa: ONE cell next to the boundary; with its radius A is given on scroll
                         # 1487-1503 (17 px): every Mario presses at least once (checked on 201 recorded passes),
                         # the first 5 px of the zone give 2 decisions of A, the rest 1.
                         # Recorded over calls 3-12 (take-off x, decisions of A; "touched" = pushed back by the
                         # side of the "?" block of x 1696 and from then on 8 px further right on the screen):
                         #   1 decision : x 1608-1643: 83 hops, 0 lost, 0 touched   (x 1584-1599: lost / touched)
                         #   2 decisions: x 1600-1620: 53 clean; x 1621-1639: 14 of 22 touched
                         #   3 decisions: x 1608-1615: 9 of 9 touched; x 1584-1599: 7 of 7 lost
                         # With the boundary at 1486 a Mario at +119..+125 takes off at x 1606-1616 with 2
                         # decisions or at x 1611-1628 with 1: both inside the clean ranges.  Steps 5-8 asked for
                         # 2 decisions from a 10 px window.
    (1496, 1640, "N"),
    (1640, 1670, "A"),   # x 1760 (dark blink states) / x 1772 (bright state): hop under the third "?" block over
    (1670, 1791, "N"),   # Goomba 9, down on Goomba 10 (a take-off at x 1752-1757 hits the side of that block)
    (1791, 1809, "A"), (1809, 1881, "H"),  # x 1910-1922: full jump over Goombas 11, 12, lands behind Goomba 14.
                         # Recorded (calls 3-12): take-off x 1912-1927: 83 clean; x 1928-1939: 33 of 45 touched
                         # the side of the bricks of x 2064 while coming down.  The line was at 1794 (x 1913-1925
                         # for a Mario at +119, up to x 1931 at +125); 3 px earlier keeps +125 inside.
    (1881, 1978, "N"),   # land x 2070-2082 (on the ground from scroll 1951-1959), run
    (1978, 1996, "A"), (1996, 2085, "H"),  # x 2098-2110: full jump over the first stairs.  Recorded (trial 11, 14
                                           # games): every take-off at x 2107-2123 came down in the gap at the wall
                                           # of stairs 2 (2-4 rows too low for its top; only x 2122 made the top),
                                           # every take-off at x >= 2128 ran into the first step and stood there.
                                           # So the gap is the real route, and the line moves 16 px earlier so that
                                           # the Marios who are further right on the screen clear stairs 1 as well.
    (2085, 2125, "A"),                     # the wall of stairs 2 in the gap: A stays held (the standing jump onto
                                           # stairs 2 starts when a random action releases A once)
    (2125, 2150, "N"),   # down the second stairs
    (2150, 2238, "A"),   # x 2270: full jump from the last steps of stairs 2 onto the top of stairs 3; also the
                         # first wall of stairs 3 (x 2354) for a Mario on foot.  Precise cells, not coarse ones:
                         # coarse cells centred at scroll 2198 and 2214 reached the codes of the last 20 px before
                         # the wall of pipe 3 (1.3-1.5 away), where A has to be released.
    (2238, 2292, "P"),   # release A (in the air, or at the walls x 2386 and x 2402 of stairs 3: there a full
                         # standing jump comes down on top with A still held, or in the pit; only the small hops of
                         # random A presses are safe).  From 2238 (was 2250): the wall x 2386 of a Mario who is
                         # 136-148 px right of the scroll was still inside the hold zone.
    (2292, 2334, "A"),   # on top of stairs 3: hop over the pit onto stairs 4.  Held up to scroll 2334 (was 2320):
                         # most Marios arrive on foot at 5-7 px per decision and need A for 6 decisions
                         # (recorded: slow hops with A for 4-5 decisions fell short in 5 of 20 cases)
    (2334, 2432, "N"),   # down stairs 4
    (2432, 2450, "A"), (2450, 2520, "H"),  # x 2552: full jump over pipe 5
    (2520, 2598, "N"),
    (2598, 2626, "A"),   # x 2718: hop over Goomba 15, down on Goomba 16 (earlier: for Marios further right on screen)
    (2626, 2700, "N"),
    (2700, 2718, "A"), (2718, SMAX, "H"),  # x 2820: jump over pipe 6 onto the last stairs; from here A is always
                                           # held: at every wall Mario jumps when a random action releases A
]

lo = np.floor(p.min(0) * 2) / 2 - 1.5
hi = np.ceil(p.max(0) * 2) / 2 + 1.5
print("axis ranges:", np.round(p.min(0), 1), np.round(p.max(0), 1))
knots = ladders(lo, hi)
import build2
build2.ARC_H, build2.STACK_H = 2.2, 1.6          # denser hold cells (step 4 had a hole in the hold over pit 2)
cells = make_cells(ZONES, grid, base, D, cnt, mu, V)
# The hop at x 1760-1775 must not be missed, but in the bright blink state its place looks like x 215-235 at the
# start and like x 996-1020 before pit 1.  So: its cells count double and have copies every 1.0 along the blink
# displacement; the cells before scroll 1655 exist only for the dark states (they have no look-alike);
# the two look-alike places get precise run cells that count double as well.
build2.STACK = 1.0
build2.ARC = 1.0
hop = make_cells([(1496, 1640, "X"), (1640, 1670, "A"), (1670, 1791, "X")], grid, base, D, cnt, mu, V)
build2.STACK, build2.ARC = 1.4, 1.6
cells = [c for c in cells if not (c["kind"] == "A" and 1640 <= c["s"] <= 1670)]
hop = [c for c in hop if c["f"] * c["nd"] >= 1.6]        # dark blink states only (no look-alike)
for c in hop:
    c["w"] = -40.0
cells += hop
# bright state: the place scroll 1652-1672 (take-off x 1772-1790) looks like the start x 224-236, and scroll
# 1640-1652 like the start x 208-224, where a hop would hit the side of the "?" block.  Two A cells sit at the
# recorded mean codes of the bright-state decisions around scroll 1658 and 1664 (the blink-corrected table is
# 0.4 away from these means, which made the cells of step 6 miss).
from placetab import BLINK
bright = BLINK[d["step"] % 12] == 0
for s0 in (1658.0, 1664.0):
    m = bright & (np.abs(d["s"] - s0) < 4.0)
    cells.append({"code": d["c"][m].mean(0), "w": -40.0, "rho2": 1.64, "s": s0, "kind": "A"})
    print("bright hop cell at scroll", s0, "rows", int(m.sum()))
build2.ARC = 0.8
stripe = make_cells([(896, 944, "A"), (944, 960, "P"), (960, 978, "A")], grid, base, D, cnt, mu, V)
build2.ARC = 1.6
cells = [c for c in cells if not (c["kind"] == "P" and 944 <= c["s"] <= 960)]
stripe = [c for c in stripe if c["kind"] == "P"]
for c in stripe:
    c["w"] = 40.0          # the release stripe before pit 1 must not be missed (it was, once, in the last trial)
cells += stripe
for c in cells:
    if c["kind"] == "P" and 86 <= c["s"] <= 107:
        c["w"] = 40.0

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
low = later & (xw == 722) & (sw > 594) & (sw < 607)          # the wall as seen by a Mario who hit a wall before
print("pipe 3: rows at the wall with scroll 594-607:", int(low.sum()))
cells.append({"code": cw[low].mean(0), "w": -20.0, "rho2": 0.8, "s": 600.0, "kind": "A"})
# Recorded positions of 168 passes (u in units of the distance wall -> top): at the wall 0.00 +- 0.14; on the pipe at
# x 742: 0.31 +- 0.14; x 750: 0.69 +- 0.20; x 759 (last decision on the pipe): 1.06 +- 0.15.  A is released for
# 0.255 < u < 0.755: a press at x 750 (37%) only bumps into the top of pipe 4, a missed press at x 759 (2%) drops
# Mario between the pipes on foot, which is much worse - so the threshold stays near x 750, not in the middle.
BANDS = [{"origin": c_wall, "direction": line / dist, "t1": 0.255 * dist, "t2": 0.755 * dist, "delta": 0.03,
          "centre": c_mid, "r2": 1.2, "weight": 100.0}]

w, info = build(base_w, mu, V, knots, cells, bands=BANDS, dither_units=8)
print(info)
np.savez("work/try17.npz", **w)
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
for a_, b_ in ((96, 104), (104, 108), (108, 112), (112, 116), (116, 120), (120, 128), (872, 884), (884, 892), (892, 904), (904, 936), (936, 944), (944, 950), (950, 956), (956, 960), (960, 966), (966, 978), (1632, 1640), (1474, 1482), (1482, 1490), (1490, 1500), (1500, 1512), (1512, 1520), (1640, 1648), (1648, 1655), (1655, 1662), (1662, 1670), (1960, 1970), (1970, 1978), (1978, 1986), (1986, 1996), (2076, 2085), (2085, 2100), (2100, 2116), (2116, 2125), (2125, 2137), (2137, 2150), (2150, 2160), (2200, 2226), (2226, 2238), (2238, 2246), (2246, 2260), (2260, 2280), (2280, 2292), (2292, 2300), (2300, 2316), (2316, 2334), (2334, 2342), (2342, 2360), (2604, 2616), (2616, 2626)):
    m = (sw >= a_) & (sw < b_)
    print("   scroll", a_, b_, "rows", int(m.sum()), "fraction A", round(frac_a(cw[m]), 2))

bl = BLINK[d["step"] % 12]
for a_, b_ in ((1632, 1640), (1640, 1648), (1648, 1656), (1656, 1662), (1662, 1670), (1670, 1678)):
    for name, mm in (("bright", bl == 0), ("dark", bl >= 0.3)):
        m = (sw >= a_) & (sw < b_) & mm
        print("   hop place scroll", a_, b_, name, "rows", int(m.sum()), "fraction A", round(frac_a(cw[m]), 2))
for a_, b_ in ((96, 100), (100, 104), (104, 108), (108, 112), (112, 116), (116, 120), (120, 124), (124, 128), (128, 134)):
    m = (sw >= a_) & (sw < b_) & (bl == 0)
    print("   start scroll", a_, b_, "(x %d-%d) bright rows" % (a_ + 115, b_ + 115), int(m.sum()), "fraction A", round(frac_a(cw[m]), 2))

# recorded decisions deep inside a run zone where the network says A: count per 20 px of scroll
out = []
for a_, b_, kind in ZONES:
    if kind in ("N", "P"):
        m = (s_all >= a_ + 3) & (s_all < b_ - 3) & (got_all == "A")
        out += (np.floor(s_all[m] / 20) * 20).astype(int).tolist()
vals, cts = np.unique(out, return_counts=True)
print("A deep inside run zones (scroll bin: rows):", dict(zip(vals.tolist(), cts.tolist())))

# hold integrity: recorded decisions inside A/H zones (more than 3 px from the ends) where the network says run
out = []
for a_, b_, kind in ZONES:
    if kind in ("A", "H"):
        m = (s_all >= a_ + 3) & (s_all < b_ - 3) & (got_all == "N")
        out += (np.floor(s_all[m] / 20) * 20).astype(int).tolist()
vals, cts = np.unique(out, return_counts=True)
print("run inside hold zones (scroll bin: rows):", dict(zip(vals.tolist(), cts.tolist())))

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
