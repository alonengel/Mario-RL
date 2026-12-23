"""Step 7 action table, in camera position s (Mario's x = s + lag; lag ~112-118 up to pipe 3, ~125 (118-134) later)."""
import numpy as np
JUMP_ZONES = [
    (0, 30, "start screen: same code as s=768..798 (same scenery 768 px later), where A must be held"),
    (140, 224, "J1 first Goomba: press at x~250-270, full jump up onto the brick row"),
    (296, 332, "J2 foot of pipe 1 (Mario stands at s=312..325): jump over it from standing"),
    (425, 521, "J3 pipe 2: press at x~540-553, come down on the corridor Goomba"),
    (600, 626, "J4 foot of pipe 3 (Mario stands at s=604..610)"),
    (700, 796, "J5 pipe 4: press at x~828-847 after dropping from pipe 3; also its foot"),
    (947, 1020, "J6 pit 1 (edge x=1100): press at x~1074-1090"),
    (1221, 1247, "J7 pit 2 (edge x=1372): 2-3 decisions of A, lands at x~1436-1470"),
    (1354, 1390, "J8 two Goombas after pit 2: press at x~1476-1494, 3 decisions"),
    (1491, 1513, "J9 Koopa (met at x~1673-1699): hop pressed at x~1612-1636 (no death at the Koopa in step 4)"),
    (1525, 1565, "J9b second chance at x~1650-1690"),
    (1627, 1676, "left WITHOUT place cells (see step 4): A only in the dark phase of the ?-blocks; 8 of 8 presses at x 1757-1785 passed the Goomba pair, the 8 games without a press died", {"skip": True}),
    (1676, 1725, "J10 hold A after that take-off"),
    (1766, 1885, "J11 two Goomba pairs met at x~1945-2059: full jump (from the single brick at 1888 if Mario came down on it). Cells that resemble s 278-290 vote 4x (2.5x was once not enough: one hold was cut at x=1937)", {"boost": 4.0}),
    (1977, 2084, "J12 first stairs (x=2144): full jump pressed at x~2103-2120 lands on the far stairs (one game did exactly that); also holds A for a Mario standing against a step"),
    (2190, 2222, "J13 second stairs (x=2368): A for a Mario standing against its first step (x=2354 -> s 2193-2220): the jump from standing puts him on the third step"),
    # 2222-2270 'no A': standing against the last steps (x 2386, 2402 -> s 2225-2268) Mario must NOT hold A. In step 6 the
    # three games that jumped up from there with A held landed on the far end of the top with A still held and ran into
    # the pit; the three that got up by a one-decision random hop landed at its near end with A released and crossed.
    (2270, 2334, "J14 fresh press on top of the second stairs: A from s=2270. Standing against the last step Mario is at s = 2402 - lag (2256-2262 for the usual lag of 140-146) and must still read 'no A' there; on the top the press then comes at x~2420-2430, before the edge at 2446. For a lag above ~155 it comes too late, below ~136 too early"),
    (2334, 2530, "no cells: flight over the pit, far stairs, pipe at 2608; the look-alikes of the start (no A, then A like J1 at the foot of the pipe) did the right thing in step 6", {"skip": True}),
    (2588, 2681, "J15 last Goomba pair (met at x~2750-2795): press at x~2728-2745, just after the low bricks end at 2750 for the head; before it 'no A' from s=2530 (x~2673), because the three games that hopped at x 2680-2708 bumped under those bricks and came down in front of the Goombas, while the game that pressed at 2748 flew over them and finished the level"),
    (2681, 2900, "J16 last pipe (x=2864) and the final stairs: hold A, so that a Mario standing against the pipe or a step jumps (the finishing game needed ~300 decisions of random hops there)", {"spacing": 16.0}),
]
S_END = 2900.0


def extra_cells(data):
    """Mario standing in the valley behind the first stairs (x=2226). Its code looks like the pipe-2 corridor (s 550-580,
    'no A'), and it runs through a cycle of exactly 8 decisions (distance 0.5 between phases, 0.08 after 8 decisions).
    The 5 cells of step 5 fired only in 2 of the 8 phases, so every jump was cut after 2 decisions.
    Now: one cell per phase of that cycle for each of the 5 recorded stays (40 cells), radius 0.75, vote 5x.
    The corridor cells give 5-6.5 votes in the corridor; with radius 0.8 and vote 8x a replay showed 7 recorded games
    getting one A decision in the air at x~675 (several valley cells adding up) - harmless there (A is released again
    before landing) but too close for comfort, hence 0.75 and 5x."""
    v = np.load("work/valley_T2.npy")[[*range(0, 24), *range(32, 40)]]   # 4 of the 5 recorded stays (the fourth is the same game as the second)
    return [{"s": 2100.0, "t": t, "R": 0.75, "label": 1, "weight": 5.0} for t in v]


def zone_of(s):
    for z in JUMP_ZONES:
        if z[0] <= s < z[1]:
            return 0 if (len(z) > 3 and z[3].get('skip')) else 1
    return 0
STRIPES = ()
