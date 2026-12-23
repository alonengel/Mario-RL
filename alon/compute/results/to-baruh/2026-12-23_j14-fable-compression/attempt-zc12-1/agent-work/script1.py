"""Step 1 action table, in camera position s (clean run: Mario's x = s + 112). Everything not listed: run (right+B)."""
# (s_start, s_end, name)  -> inside: right+A+B
JUMP_ZONES = [
    (0, 30, "start screen: its code is the same as at s=768..798 (same scenery 768 px later), where A must be held"),
    (140, 224, "J1 first Goomba: press at x~245-271, full jump up onto the brick row, the Goomba passes below"),
    (302, 328, "J2 foot of pipe 1 (stuck position s=322 minus camera lag): jump when standing against it"),
    (408, 512, "J3 pipe 2: press at x~517-543, full jump over it, come down at x~680-705 on/just beyond the corridor Goomba"),
    (596, 626, "J4 foot of pipe 3 (s=610 minus lag): jump against the wall, slide up"),
    (700, 796, "J5 pipe 4: press at x~815-840 after dropping from pipe 3, full jump; also covers its foot (s<=786)"),
    (947, 1020, "J6 pit 1 (x 1104-1136): press at x~1060-1090"),
    (1229, 1290, "J7 pit 2 (x 1376-1424): press at x~1342-1368"),
]
S_END = 1269.0  # last camera position recorded so far


def zone_of(s):
    for a, b, _ in JUMP_ZONES:
        if a <= s < b:
            return 1
    return 0
