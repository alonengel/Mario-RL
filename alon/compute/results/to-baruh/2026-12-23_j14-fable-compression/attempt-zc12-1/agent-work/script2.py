"""Step 2 action table, in camera position s (Mario's x = s + lag, lag 112 clean, 115-130 after bumping into walls)."""
JUMP_ZONES = [
    (0, 30, "start screen: same code as s=768..798 (same scenery 768 px later), where A must be held"),
    (140, 224, "J1 first Goomba: press at x~250-270, full jump up onto the brick row (worked in 29/30 games)"),
    (296, 332, "J2 foot of pipe 1 (Mario stands at s=312..325): jump over it from standing; wider than before"),
    (425, 521, "J3 pipe 2: press one decision later than in step 1 (x~540-550 instead of 525-537) -> come down ON the corridor Goomba"),
    (588, 626, "J4 foot of pipe 3 (Mario stands at s=594..610): starts 8 px earlier so the standing position is never on the edge"),
    (700, 796, "J5 pipe 4: press at x~828-847 after dropping from pipe 3 (worked); also its foot"),
    (947, 1020, "J6 pit 1 (edge x=1100): press at x~1074-1090 (worked)"),
    (1225, 1239, "J7 pit 2 (edge x=1372): now only a 1-decision hop, to land at x~1430-1445 instead of 1510"),
    (1354, 1450, "J8 two Goombas after pit 2: press at x~1478-1496: head-bump under the brick at 1504 and come down on the first, or fly over both"),
]


def zone_of(s):
    for a, b, _ in JUMP_ZONES:
        if a <= s < b:
            return 1
    return 0
