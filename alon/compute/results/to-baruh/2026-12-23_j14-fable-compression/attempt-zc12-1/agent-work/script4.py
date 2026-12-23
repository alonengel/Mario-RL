"""Step 4 action table, in camera position s (Mario's x = s + lag; lag ~112-118 up to pipe 3, ~125 (118-134) from the pits on)."""
JUMP_ZONES = [
    (0, 30, "start screen: same code as s=768..798 (same scenery 768 px later), where A must be held"),
    (140, 224, "J1 first Goomba: press at x~250-270, full jump up onto the brick row"),
    (296, 332, "J2 foot of pipe 1 (Mario stands at s=312..325): jump over it from standing"),
    (425, 521, "J3 pipe 2: press at x~540-553, come down on the corridor Goomba"),
    (600, 626, "J4 foot of pipe 3 (Mario stands at s=604..610)"),
    (700, 796, "J5 pipe 4: press at x~828-847 after dropping from pipe 3; also its foot"),
    (947, 1020, "J6 pit 1 (edge x=1100): press at x~1074-1090"),
    (1221, 1247, "J7 pit 2 (edge x=1372): 2-3 decisions of A, lands at x~1436-1470"),
    (1354, 1390, "J8 two Goombas after pit 2: press at x~1476-1494, 3 decisions (20 of 21 passed in step 3)"),
    (1491, 1513, "J9 Koopa (met at x~1673-1699): hop pressed at x~1612-1636; all 7 recorded hops from there came down on it or passed over"),
    # 1513-1525: one cell of 'no A' so that a Mario who was still in the air at J9 releases A after landing
    (1525, 1565, "J9b second chance at x~1650-1690: rises against the side of the ?-block at 1696 and gets on top, Koopa passes below (3 of 3 recorded)"),
    (1627, 1676, "left WITHOUT place cells: in the light phase of the blinking ?-blocks this stretch has the same code as s 859-894 and 85-133 (both must stay 'no A'); in their dark phase no cell matches and the default (A) presses at x~1752-1800 = the take-off that passed the Goomba pair in step 3", {"skip": True}),
    (1676, 1725, "J10 hold A after that take-off (same code as the first Goomba jump J1, 1536 px earlier)"),
    (1781, 1885, "J11 two Goomba pairs met at x~1945-2059: one full jump pressed at x~1906-1930 (after the low brick at 1888)"),
    (1977, 2084, "J12 stairs from x=2144: full jump pressed at x~2102-2115 to fly over the first stairs and the 32-px valley behind them"),
]
S_END = 2125.0


def zone_of(s):
    for z in JUMP_ZONES:
        if z[0] <= s < z[1]:
            return 0 if (len(z) > 3 and z[3].get('skip')) else 1
    return 0
