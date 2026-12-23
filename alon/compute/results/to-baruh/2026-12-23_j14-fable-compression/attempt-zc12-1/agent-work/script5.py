"""Step 5 action table, in camera position s (Mario's x = s + lag; lag ~112-118 up to pipe 3, ~125 (118-134) later)."""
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
    (1781, 1885, "J11 two Goomba pairs met at x~1945-2059: full jump pressed at x~1906-1930. In step 4 the hold was broken after 1-2 decisions by the look-alike s=278-290 (end of the first brick row, 'no A'): the J11 cells there now vote 2.5x"),
    (1977, 2084, "J12 first stairs (x=2144): full jump pressed at x~2103-2120 lands on the far stairs (one game did exactly that); also holds A for a Mario standing against a step"),
    (2212, 2278, "J13 second stairs (x=2368): A for a Mario standing against one of its steps (x 2354, 2370, 2386, 2402; camera lag there 134-140 -> s 2214-2268)"),
    (2278, 2292, "one cell of 'no A' on top of the second stairs (x~2415-2429): releases A, which is still held from the jump onto the top", {"label": 0, "weight": 3.0}),
    (2292, 2334, "J14 fresh press on top of the second stairs (x~2429-2446) to jump the pit at 2448-2480, where both games that got there walked in with A held"),
]
S_END = 2334.0


def extra_cells(data):
    """Mario standing in the valley behind the first stairs (x=2226): its code looks like the pipe-2 corridor (s 550-580,
    'no A', distance ~0.8), so the general rule leaves him there for ever. Hand-placed cells on the codes recorded while
    standing there (two games, camera 2084 and 2104, and three points in between), radius 0.6 (no recorded decision of
    the proven part of the level comes closer than 0.71), vote 3x: press A -> jump up the 64-px wall from standing."""
    v = np.load("work/valley_T.npy")
    out = []
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        out.append({"s": 2084.0 + 20.0 * (1 - f), "t": f * v[0] + (1 - f) * v[1], "R": 0.6, "label": 1, "weight": 3.0})
    return out


def zone_of(s):
    for z in JUMP_ZONES:
        if z[0] <= s < z[1]:
            return 0 if (len(z) > 3 and z[3].get('skip')) else 1
    return 0
