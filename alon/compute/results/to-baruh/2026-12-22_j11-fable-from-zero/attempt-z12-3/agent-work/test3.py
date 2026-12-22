"""Check a hand-written network against its plain-Python rules on made-up static maps (general scenes,
pipe tops, the bonus room) and on the recorded maps of scoring calls.
    python work/test3.py NET.npz REFMODULE [CALL ...]
"""
import importlib
import sys

import numpy as np
import torch

sys.path.insert(0, "work")
sys.path.insert(0, ".")
from mario_tool import forward  # noqa: E402
from test1 import random_scene  # noqa: E402

ref = importlib.import_module(sys.argv[2])
ROWS, COLS = 13, 16


def pipe_scene(rng):
    """Mario on / near the top of a 4-high 2-wide pipe (or a stair top that looks similar)."""
    base = np.zeros((ROWS, COLS), np.uint8)
    base[11:] = 1
    p = int(rng.integers(3, 12))
    base[7:11, p:p + 2] = 1
    kind = rng.integers(0, 4)
    if kind == 1 and p >= 8:                      # the 3-high pipe 8 columns to the left
        base[8:11, max(p - 8, 0):p - 6] = 1
    if kind == 2:                                 # stairs up to the left
        for k in range(1, 4):
            if p - k >= 0:
                base[7 + k:11, p - k] = 1
    if kind == 3:                                 # pit to the right
        base[7:, p + 2:p + 4] = 0
    maps = []
    c = p + int(rng.integers(-1, 3))
    r = 6 if rng.random() < 0.8 else int(rng.integers(3, 7))
    for f in range(4):
        m = base.copy()
        cc = int(np.clip(c + (rng.integers(-1, 2) if f < 3 else 0), 0, COLS - 1))
        rr = r if rng.random() < 0.8 else max(r - 1, 0)
        if f == 3:
            cc, rr = int(np.clip(c, 0, COLS - 1)), r
        if m[rr, cc] == 0:
            m[rr, cc] = 3
        else:
            m[max(rr - 1, 0), cc] = 3
        for _ in range(rng.integers(0, 3)):
            er, ec = 10, int(rng.integers(0, COLS))
            if m[er, ec] == 0:
                m[er, ec] = 2
        maps.append(m)
    return np.stack(maps)


def room_scene(rng):
    base = np.zeros((ROWS, COLS), np.uint8)
    base[11:] = 1
    base[:11, 0] = 1
    base[:11, 15] = 1
    base[0, 4:11] = 1
    base[8:11, 4:11] = 1
    base[9:11, 13:15] = 1
    maps = []
    r, c = int(rng.integers(3, 11)), int(rng.integers(1, 15))
    for f in range(4):
        m = base.copy()
        rr = int(np.clip(r + rng.integers(-1, 2), 1, 10))
        cc = int(np.clip(c + rng.integers(-1, 2), 1, 14))
        if f == 3:
            rr, cc = r, c
        while m[rr, cc] != 0 and rr > 1:
            rr -= 1
        m[rr, cc] = 3
        maps.append(m)
    return np.stack(maps)


def check(w, maps, name):
    tw = {k: torch.from_numpy(v) for k, v in w.items()}
    with torch.no_grad():
        q, hidden = forward(tw, torch.from_numpy(maps))
    act = q.argmax(1).numpy()
    want = np.array([ref.decide(m)[0] for m in maps])
    bad = np.flatnonzero(act != want)
    counts = {int(a): int((want == a).sum()) for a in np.unique(want)}
    print(f"{name}: {len(maps)} maps, reference actions {counts}, mismatches {len(bad)}")
    for i in bad[:3]:
        print("  mismatch", i, "net", act[i], "ref", ref.decide(maps[i]), "q", q[i].numpy().round(2))
        for f in range(4):
            print("   frame", f)
            for row in maps[i][f]:
                print("    " + "".join(".#eM"[v] for v in row))
    return len(bad)


def recorded(call):
    t = np.load(f"log/calls/{int(call):03d}/trace.npz")
    pic, ep = t["picture"], t["episode"]
    out = []
    for i in range(len(pic)):
        j = [k if (k >= 0 and ep[k] == ep[i]) else None for k in (i - 3, i - 2, i - 1, i)]
        for a in range(2, -1, -1):
            if j[a] is None:
                j[a] = j[a + 1]
        out.append(pic[j])
    return np.stack(out)


if __name__ == "__main__":
    w = dict(np.load(sys.argv[1]))
    rng = np.random.default_rng(1)
    bad = check(w, np.stack([random_scene(rng) for _ in range(20000)]), "made-up general maps")
    bad += check(w, np.stack([pipe_scene(rng) for _ in range(10000)]), "made-up pipe tops")
    bad += check(w, np.stack([room_scene(rng) for _ in range(5000)]), "made-up bonus room")
    for call in sys.argv[3:]:
        bad += check(w, recorded(call), f"recorded maps of call {call}")
    print("OK" if bad == 0 else "FAILED")
