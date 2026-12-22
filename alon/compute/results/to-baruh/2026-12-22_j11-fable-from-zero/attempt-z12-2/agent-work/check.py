"""Checks, on hand-made maps, that a built network does what its design says.  No game is played.

Usage:  python work/check.py NET.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mario_tool import forward  # noqa: E402  (only forward() is used)


def ground(pits=()):
    g = np.zeros((13, 16), np.uint8)
    g[11:13, :] = 1
    for c in pits:
        if 0 <= c < 16:
            g[11:13, c] = 0
    return g


def frame(mario, solids=(), enemies=(), pits=(), big=False):
    g = ground(pits)
    for r, c in solids:
        if 0 <= r < 13 and 0 <= c < 16:
            g[r, c] = 1
    for r, c in enemies:
        if 0 <= r < 13 and 0 <= c < 16 and g[r, c] == 0:
            g[r, c] = 2
    if mario is not None:
        r, c = mario
        g[r, c] = 3
        if big and r > 0:
            g[r - 1, c] = 3
    return g


def act(w, frames):
    x = torch.from_numpy(np.stack(frames)[None].astype(np.uint8))
    q, _ = forward(w, x)
    return int(q.argmax(dim=1).item()), q[0].numpy()


def pipe(col, height):
    return [(10 - k, col + d) for k in range(height) for d in (0, 1)]


def main(path):
    w = {k: torch.from_numpy(v) for k, v in np.load(path).items()}
    bad = 0

    def expect(name, frames, want):
        nonlocal bad
        a, q = act(w, frames)
        ok = a in want if isinstance(want, (set, tuple)) else a == want
        bad += not ok
        if not ok:
            print(f"FAIL {name}: action {a}, wanted {want}; q[1]={q[1]:.2f} q[2]={q[2]:.2f}")

    for big in (False, True):
        for c in range(0, 12):
            tag = f"big={big} col={c}"
            kw = dict(big=big)
            # standing on flat ground for 4 maps -> walk
            expect(f"flat {tag}", [frame((10, c), **kw)] * 4, 1)
            # wall right next to him -> jump
            expect(f"wall1 {tag}", [frame((10, c), solids=pipe(c + 1, 2), **kw)] * 4, 2)
            # wall two cells away -> not yet
            expect(f"wall2 {tag}", [frame((10, c), solids=pipe(c + 2, 2), **kw)] * 4, 1)
            # enemy 1 and 2 cells right -> jump; 3 cells -> not yet; enemy behind -> walk
            expect(f"enemy1 {tag}", [frame((10, c), enemies=[(10, c + 1)], **kw)] * 4, 2)
            expect(f"enemy2 {tag}", [frame((10, c), enemies=[(10, c + 2)], **kw)] * 4, 2)
            expect(f"enemy3 {tag}", [frame((10, c), enemies=[(10, c + 3)], **kw)] * 4, 1)
            expect(f"enemy-1 {tag}", [frame((10, c), enemies=[(10, c - 1)], **kw)] * 4, 1)
            # enemy on another row -> walk
            expect(f"enemy up {tag}", [frame((10, c), enemies=[(8, c + 1)], **kw)] * 4, 1)
            # pit right after his column -> jump; pit two columns away -> not yet
            expect(f"pit1 {tag}", [frame((10, c), pits=[c + 1, c + 2], **kw)] * 4, 4)
            expect(f"pit2 {tag}", [frame((10, c), pits=[c + 2, c + 3], **kw)] * 4, 3)
            expect(f"pit3 {tag}", [frame((10, c), pits=[c + 3, c + 4], **kw)] * 4, 1)
            expect(f"pit behind {tag}", [frame((10, c), pits=[c - 2, c - 1], **kw)] * 4, 1)
            # on top of a pipe: left half walk, right half (ledge) jump
            expect(f"pipe top left {tag}", [frame((8, c), solids=pipe(c, 2), **kw)] * 4, 1)
            expect(f"pipe top right {tag}", [frame((8, c), solids=pipe(c - 1, 2), **kw)] * 4, 2)
            # Mario column moved by one between maps (window scroll) -> same answers
            for d in (-1, 1):
                if 0 <= c + d < 16:
                    fs = [frame((10, c + d), solids=pipe(c + 1 + d, 2), **kw)] * 3 + [frame((10, c), solids=pipe(c + 1, 2), **kw)]
                    expect(f"wall1 shifted {d} {tag}", fs, 2)
            # landing: decision of landing -> no A, even with a wall; next decision -> A
            air = frame((9, c), solids=pipe(c + 1, 3), **kw)
            air2 = frame((8, c), solids=pipe(c + 1, 3), **kw)
            gnd = frame((10, c), solids=pipe(c + 1, 3), **kw)
            expect(f"landing {tag}", [air2, air2, air, gnd], 1)
            expect(f"landing+1 {tag}", [air2, air, gnd, gnd], 2)
            expect(f"landing+2 (A stuck -> release once) {tag}", [air, gnd, gnd, gnd], 1)
            expect(f"landing+3 {tag}", [gnd, gnd, gnd, gnd], 2)
            # rising in the air: hold A
            up = [frame((10, c), **kw), frame((9, c), **kw), frame((8, c), **kw), frame((7, c), **kw)]
            expect(f"rise fast {tag}", up, 2)
            expect(f"rise 1 {tag}", [frame((10, c), **kw)] * 3 + [frame((9, c), **kw)], 2)
            expect(f"rise slow {tag}", [frame((8, c), **kw), frame((7, c), **kw), frame((7, c), **kw), frame((7, c), **kw)], 2)
            # apex (3 decisions on the same row) and falling: release A
            expect(f"apex {tag}", [frame((7, c), **kw)] * 4, 1)
            expect(f"fall {tag}", [frame((6, c), **kw), frame((6, c), **kw), frame((7, c), **kw), frame((8, c), **kw)], 1)
            # rising, pit starting 4 or 5 columns ahead -> release (short hop); 1, 2 ahead / under him -> hold
            for k, want in ((6, 2), (5, 1), (4, 1), (2, 4), (1, 4), (0, (2, 4)), (-1, (2, 4)), (-2, 2)):
                if c + k + 2 <= 13 and c + k >= 0:
                    fs = [frame((10, c), pits=[c + k, c + k + 1, c + k + 2], **kw)] * 3 + [frame((9, c), pits=[c + k, c + k + 1, c + k + 2], **kw)]
                    expect(f"rise pit3 at +{k} {tag}", fs, want)
            for k, want in ((3, 1),):
                if c + k + 2 <= 13:
                    fs = [frame((10, c), pits=[c + k, c + k + 1, c + k + 2], **kw)] * 3 + [frame((9, c), pits=[c + k, c + k + 1, c + k + 2], **kw)]
                    expect(f"rise pit3 at +3 {tag}", fs, want)
                    fs = [frame((10, c), pits=[c + k, c + k + 1], **kw)] * 3 + [frame((9, c), pits=[c + k, c + k + 1], **kw)]
                    expect(f"rise pit2 at +3 {tag}", fs, 2)
            # rising next to a tall pipe: hold
            fs = [frame((10, c), solids=pipe(c + 1, 4), **kw), frame((9, c), solids=pipe(c + 1, 4), **kw),
                  frame((8, c), solids=pipe(c + 1, 4), **kw), frame((8, c), solids=pipe(c + 1, 4), **kw)]
            expect(f"rise at pipe {tag}", fs, 2)
    # no Mario on the map -> walk
    expect("no mario", [frame(None)] * 4, 1)
    print("checks failed:", bad)


if __name__ == "__main__":
    main(sys.argv[1])
