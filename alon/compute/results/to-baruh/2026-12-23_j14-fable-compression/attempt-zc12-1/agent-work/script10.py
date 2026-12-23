"""Step 10 action table, in camera position s (Mario's x = s + lag; lag ~112-118 up to pipe 3, ~125 (118-134) later)."""
import numpy as np
JUMP_ZONES = [
    (0, 30, "start screen: same code as s=768..798 (same scenery 768 px later), where A must be held"),
    (140, 332, "J1 first Goomba (press at x~250-270, full jump onto the brick row) and J2 foot of pipe 1, now ONE zone: A stays held on the brick row and during the drop to the foot of pipe 1. Reason: the end of the brick row (s 278-290, so far 'no A') has the same code as s 1800-1816, in the middle of the hold of the long jump J11, and in some games 'no A' won there for one decision and cut that jump (3 deaths in the last two trials). With A held through, both places want A. At the start this changes little: most Marios already pressed A during the drop and then stood at the foot of pipe 1 with A held until a random action released it"),
    (425, 521, "J3 pipe 2: press at x~540-553, come down on the corridor Goomba"),
    (600, 626, "J4 foot of pipe 3 (Mario stands at s=604..610)"),
    (700, 796, "J5 pipe 4: press at x~828-847 after dropping from pipe 3; also its foot"),
    (919, 1020, "J6 pit 1 (edge x=1100): press at x~1044-1060 (was 1074-1090), full jump. Why earlier: a random A press in the 4-5 decisions before the take-off makes a short hop into the pit (it killed 3 games in steps 1-8); from x=1044 on such a hop is simply continued by this zone into the full jump, which halves that window. And a game with a camera lag of 146 pressed at x=1102, behind the edge"),
    (1221, 1247, "J7 pit 2 (edge x=1372): 2-3 decisions of A, lands at x~1436-1470"),
    (1354, 1390, "J8 two Goombas after pit 2: press at x~1476-1494, 3 decisions"),
    (1491, 1513, "J9 Koopa (met at x~1673-1699): hop pressed at x~1612-1636 (no death at the Koopa in step 4)"),
    (1525, 1565, "J9b second chance at x~1650-1690"),
    (1627, 1676, "left WITHOUT place cells (see step 4): A only in the dark phase of the ?-blocks; 8 of 8 presses at x 1757-1785 passed the Goomba pair, the 8 games without a press died", {"skip": True}),
    (1676, 1725, "J10 hold A after that take-off"),
    (1774, 1885, "J11 two Goomba pairs met at x~1945-2059: full jump pressed at x~1899-1919. Over calls 6-9, ground presses at x<=1893 landed in front of the fourth Goomba in 7 of 11 cases, presses at 1894-1915 in 2 of 20; so the zone starts 8 px later than in step 8. The price: a Mario who came down on the single brick at 1888 no longer gets his press while on it (about one game per call)"),
    (1977, 2084, "J12 first stairs (x=2144): full jump pressed at x~2103-2120 lands on the far stairs (one game did exactly that); also holds A for a Mario standing against a step"),
    (2190, 2222, "J13 second stairs (x=2368): A for a Mario at its first step (x=2354 -> s 2193-2226): the jump puts him on the third step or on the top"),
    # 2222-2285 'no A': standing against the last step (x=2402) Mario is at s = 2402 - lag. In step 7 the 4 games that died
    # in the pit had come up quickly with a lag of 128-140 (s 2262-2274); my 'A' zone began at 2270, they pressed A while
    # standing, jumped with A held and walked off the far end of the top. So 'no A' now reaches to 2285.
    (2285, 2334, "J14 fresh press on top of the second stairs: for a lag of 128-146 this is x~2420-2438, before the edge at 2446. A Mario who waited long on the steps (lag above ~150) gets it too late"),
    (2334, 2530, "no cells: flight over the pit, far stairs, pipe at 2608; the look-alikes of the start (no A, then A like J1 at the foot of the pipe) did the right thing in step 6", {"skip": True}),
    (2588, 2672, "J15 last Goomba pair (met at x~2750-2795): press at x~2728-2745, just after the low bricks end; before it 'no A' from s=2530"),
    (2672, 2684, "one cell of 'no A' at x~2806-2842 (camera lag 134-158), before the foot of the last pipe at x=2850: a Mario who came down on the Goombas and bounced arrives there with A held and then stood at the pipe with A held until a surviving Goomba walked into him from behind (step 9, game 0). With A released here he presses again at the pipe and jumps. A Mario flying over the pipe passes this cell near the top of his jump", {"label": 0, "weight": 3.0}),
    (2684, 2900, "J16 last pipe (x=2864) and the final stairs: hold A, so that a Mario standing against the pipe or a step jumps", {"spacing": 16.0}),
]
S_END = 2900.0


def extra_cells(data):
    """1. Valley behind the first stairs (x=2226). The codes recorded while standing there turn out to be one fixed point
       per stay (the 8 'phase' templates of a stay differ by 0.1; the 8-decision cycle I saw in step 5 was the network's
       own periodic jump attempts), but the fixed points of different stays lie 0.5-2 apart (camera lag, digits in the
       status bar). In step 8 a game with a lag of 118 stood 0.68 from the nearest cell and got A in 1 of 8 decisions.
       Now: one cell per recorded stay (6 stays, vote 40x = the former 8 cells x 5) and the 8 templates of the stay in
       which Mario kept jumping (vote 5x each), all with radius 1.0 instead of 0.75. A cell this wide can fire for one
       decision in the pipe-2 corridor while Mario is in the air there; A is released again before he lands.
    2. Goomba pair met at x~1785: cells for the medium blink phases (step 8; 8 of 8 games that got such a decision between
       x 1752 and 1790 pressed A there)."""
    v = np.load("work/valley_T3.npy")            # (6 stays, 8 phases, 32)
    out = [{"s": 2100.0, "t": v[k].mean(0), "R": 0.85, "label": 1, "weight": 40.0} for k in (0, 1, 3, 4, 5)]
    out += [{"s": 2100.0, "t": t, "R": 0.85, "label": 1, "weight": 5.0} for t in v[2]]
    b = np.load("work/blink_cells.npz")
    out += [{"s": 1645.0, "t": t, "R": float(r), "label": 1, "weight": 5.0} for t, r in zip(b["t"], b["r"])]
    # 3. (step 10) 'no A' cells for the dark/medium blink phases just BEFORE that stretch (camera 1580-1627, x~1705-1752):
    #    there no place cell matched in those phases and the default pressed A too early (short hop into the side of
    #    the ?-block at 1792 or down in front of the Goombas: 5 recorded deaths). Phase 8 is left alone between 1600 and
    #    1627: a press there is held for 4 decisions and carried Mario over the ?-block in 3 of 3 cases.
    c = np.load("work/blink_block_cells.npz")
    out += [{"s": 1610.0, "t": t, "R": float(r), "label": 0, "weight": 5.0} for t, r in zip(c["t"], c["r"])]
    return out


def zone_of(s):
    for z in JUMP_ZONES:
        if z[0] <= s < z[1]:
            return 0 if (len(z) > 3 and z[3].get('skip')) else 1
    return 0
STRIPES = ()
