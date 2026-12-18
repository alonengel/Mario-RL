"""Check on hand-drawn maps that the designed network takes the action I meant. Usage: check.py FILE.npz"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mario_tool import forward  # noqa: E402

EMP, SOL, ENE, MAR = 0, 1, 2, 3


def ground(pits=()):
    g = np.zeros((13, 16), np.uint8)
    g[11:13, :] = SOL
    for c in pits:
        g[11:13, c] = EMP
    return g


def scene(marios, solids=(), enemies=(), pits=()):
    """marios: 4 (row, col) oldest first (or one, repeated). Returns (4, 13, 16)."""
    if isinstance(marios, tuple):
        marios = [marios] * 4
    out = []
    for (r, c) in marios:
        g = ground(pits)
        for s in solids:
            g[s] = SOL
        for e in enemies:
            g[e] = ENE
        if r is not None:
            g[r, c] = MAR
        out.append(g)
    return np.stack(out)


def act(w, maps):
    tw = {k: torch.from_numpy(v) for k, v in w.items()}
    q, h = forward(tw, torch.from_numpy(np.asarray(maps)[None]))
    return int(q.argmax(dim=1).item()), q[0].numpy()


def main(path):
    with np.load(path) as z:
        w = {k: z[k] for k in z.files}
    bad = 0

    def expect(name, maps, want):
        nonlocal bad
        a, q = act(w, maps)
        ok = a == want
        bad += not ok
        if not ok or "-v" in sys.argv:
            print(("ok  " if ok else "BAD ") + f"{name}: action {a}, wanted {want}   q3={q[3]:.1f} q4={q[4]:.1f} q6={q[6]:.1f}")

    for c in range(0, 12):
        expect(f"flat c={c}", scene((10, c)), 3)
        for d in (1, 2, 3):
            expect(f"enemy +{d} c={c}", scene((10, c), enemies=[(10, c + d)]), 4)
        expect(f"enemy +4 c={c}", scene((10, c), enemies=[(10, c + 4)]), 3)
        expect(f"enemy other row c={c}", scene((10, c), enemies=[(8, c + 1)]), 3)
        expect(f"wall +2 c={c}", scene((10, c), solids=[(10, c + 2), (9, c + 2)]), 4)
        expect(f"wall +3 c={c}", scene((10, c), solids=[(10, c + 3), (9, c + 3)]), 3)
        expect(f"block overhead c={c}", scene((10, c), solids=[(7, c + 1), (7, c + 2)]), 3)
        expect(f"pit +1 c={c}", scene((10, c), pits=[c + 1, c + 2]), 4)
        expect(f"pit +2 c={c}", scene((10, c), pits=[c + 2, c + 3]), 3)
        expect(f"rising c={c}", scene([(10, c), (10, c), (10, c), (9, c)]), 4)
        expect(f"rising scroll c={c}", scene([(10, c + 1), (10, c + 1), (10, c + 1), (9, c)]), 4)
        expect(f"apex c={c}", scene([(9, c), (8, c), (7, c), (7, c)]), 4)
        expect(f"falling c={c}", scene([(7, c), (7, c), (8, c), (9, c)]), 3)
        expect(f"landing by wall c={c}", scene([(8, c), (8, c), (9, c), (10, c)], solids=[(10, c + 1), (9, c + 1)]), 3)
        expect(f"stand by wall 2 maps c={c}", scene([(8, c), (9, c), (10, c), (10, c)], solids=[(10, c + 1), (9, c + 1)]), 4)
        expect(f"blocked 4 maps c={c}", scene((10, c), solids=[(10, c + 1), (9, c + 1)]), 6)
        expect(f"walk off ledge c={c}", scene((8, c + 1), solids=[(9, c), (10, c), (9, c - 1), (10, c - 1)] if c else [(9, c), (10, c)]), 3)
        expect(f"over pit same row c={c}", scene((10, c), pits=[c, c + 1]), 4)
        # on top of a 4-high stair top, pit to the right
        expect(f"stair top, pit c={c}", scene((6, c), solids=[(r, c) for r in range(7, 11)], pits=[c + 1, c + 2]), 4)
        expect(f"pipe top, ground right c={c}", scene((6, c), solids=[(r, c) for r in range(7, 11)]), 3)
        # rising beside a pipe, same row for two maps: must keep holding
        pipe = [(r, c + 1) for r in range(7, 11)]
        expect(f"beside pipe same row c={c}", scene([(10, c), (9, c), (8, c), (8, c)], solids=pipe), 4)
        expect(f"above pipe edge same row c={c}", scene([(7, c), (7, c), (6, c), (6, c)], solids=pipe), 4)
    # big Mario (two cells)
    g = scene((10, 7))
    g[:, 9, 7] = MAR
    expect("big flat", g, 3)
    g2 = g.copy()
    g2[:, 10, 9] = ENE
    expect("big enemy +2", g2, 4)
    g3 = g.copy()
    g3[3, 9, 7] = EMP
    g3[3, 10, 7] = EMP
    g3[3, 8, 7] = MAR
    g3[3, 9, 7] = MAR
    expect("big rising", g3, 4)
    expect("no mario", scene((None, 0)), 3)
    print("all good" if not bad else f"{bad} BAD")


if __name__ == "__main__":
    main(sys.argv[1])
