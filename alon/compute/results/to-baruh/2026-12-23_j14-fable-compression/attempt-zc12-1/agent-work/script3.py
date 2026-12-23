"""Step 3 action table, in camera position s (Mario's x = s + lag; lag 112 clean, 112-118 after pipe 1, 122-128 at the pits)."""
JUMP_ZONES = [
    (0, 30, "start screen: same code as s=768..798 (same scenery 768 px later), where A must be held"),
    (140, 224, "J1 first Goomba: press at x~250-270, full jump up onto the brick row"),
    (296, 332, "J2 foot of pipe 1 (Mario stands at s=312..325): jump over it from standing"),
    (425, 521, "J3 pipe 2: press at x~540-553, come down on the corridor Goomba (worked in step 2 whenever no random action interfered)"),
    (600, 626, "J4 foot of pipe 3: Mario stands at s=604..610; start moved back from 588 to 600 so that A is not pressed during the last air decision of the stomp bounce (s 590-598)"),
    (700, 796, "J5 pipe 4: press at x~828-847 after dropping from pipe 3; also its foot"),
    (947, 1020, "J6 pit 1 (edge x=1100): press at x~1074-1090"),
    (1221, 1247, "J7 pit 2 (edge x=1372): two cells wide now (26 px) - the one-cell zone of step 2 was outvoted by its neighbours and never fired"),
    (1354, 1450, "J8 two Goombas after pit 2: press at x~1476-1494 (untested so far)"),
]


def zone_of(s):
    for a, b, _ in JUMP_ZONES:
        if a <= s < b:
            return 1
    return 0
