"""Like test3.py, plus made-up scenes with a 3-high pipe and a Goomba behind it.
    python work/test5.py NET.npz REFMODULE [CALL ...]
"""
import sys

import numpy as np

sys.path.insert(0, "work")
import test3  # noqa: E402  (reads the same argv: net, ref module, calls)
from test3 import check, recorded, pipe_scene, room_scene, random_scene, ROWS, COLS  # noqa: E402


def p2_scene(rng):
    base = np.zeros((ROWS, COLS), np.uint8)
    base[11:] = 1
    p = int(rng.integers(2, 12))
    h = 3 if rng.random() < 0.8 else int(rng.integers(2, 5))
    base[11 - h:11, p:p + 2] = 1
    if rng.random() < 0.3 and p + 10 < COLS:
        base[7:11, p + 8:p + 10] = 1                       # the 4-high pipe behind it
    if rng.random() < 0.15 and p >= 1:
        base[9:11, p - 1] = 1                              # looks like a stair instead
    mode = rng.integers(0, 3)                              # on top / in the air above / on the ground before it
    if mode == 0:
        r, c = 10 - h, p + int(rng.integers(0, 2))
    elif mode == 1:
        r, c = 10 - h - int(rng.integers(1, 3)), p + int(rng.integers(-1, 3))
    else:
        r, c = 10, p - int(rng.integers(1, 5))
    c = int(np.clip(c, 0, COLS - 1))
    stay = rng.random() < 0.5
    maps = []
    for f in range(4):
        m = base.copy()
        cc = c if (stay or f == 3) else int(np.clip(c + rng.integers(-1, 2), 0, COLS - 1))
        rr = r if (stay or f == 3) else int(np.clip(r + rng.integers(-1, 2), 0, 10))
        while m[rr, cc] != 0 and rr > 0:
            rr -= 1
        m[rr, cc] = 3
        for _ in range(rng.integers(0, 3)):
            ec = p + 2 + int(rng.integers(0, 7))
            if ec < COLS and m[10, ec] == 0:
                m[10, ec] = 2
        maps.append(m)
    return np.stack(maps)


if __name__ == "__main__":
    w = dict(np.load(sys.argv[1]))
    rng = np.random.default_rng(2)
    bad = check(w, np.stack([random_scene(rng) for _ in range(20000)]), "made-up general maps")
    bad += check(w, np.stack([pipe_scene(rng) for _ in range(10000)]), "made-up 4-high pipe tops")
    bad += check(w, np.stack([p2_scene(rng) for _ in range(15000)]), "made-up 3-high pipe scenes")
    bad += check(w, np.stack([room_scene(rng) for _ in range(5000)]), "made-up bonus room")
    for call in sys.argv[3:]:
        bad += check(w, recorded(call), f"recorded maps of call {call}")
    print("OK" if bad == 0 else "FAILED")
