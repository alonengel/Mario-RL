"""Check that network 1 computes the rules I meant: compare forward() with the same rules written in plain numpy,
on the maps recorded by earlier scoring calls.   check1.py NET.npz CALL [CALL ...]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from netlib import run_forward, stacks_from_trace


def rules(maps):
    """The intended decision for one stack (4, 13, 16): (jump?, dict of rule values)."""
    new, prev = maps[3], maps[2]

    def feet(p):
        out = []
        for y in range(13):
            for x in range(16):
                if p[y, x] == 3 and not (y + 1 < 13 and p[y + 1, x] == 3):
                    out.append((y, x))
        return out

    def solid(p, y, x):
        return 0 <= y < 13 and 0 <= x < 16 and p[y, x] == 1

    def air(p):
        return sum(1 for (y, x) in feet(p) if not solid(p, y + 1, x))

    f = feet(new)
    wadj = sum(1 for (y, x) in f if solid(new, y, x + 1))
    wdiag = sum(1 for (y, x) in f if not solid(new, y + 1, x) and solid(new, y + 1, x + 1))
    landed = max(0, air(prev) - air(new))
    pit = 0
    a = air(new)
    for (y, x) in f:
        g0 = solid(new, 11, x)
        g1 = solid(new, 11, x + 1) or x + 1 > 15
        pit += max(0, 2 - int(g0) - int(g1))
        if x + 2 <= 15:
            pit += max(0, 1 + a - int(solid(new, 11, x + 2)) - 1)
    en = 0
    for (y, x) in f:
        for dx in (1, 2, 3):
            if x + dx < 16 and new[y, x + dx] == 2:
                en += 1
        for r in range(y + 1, 13):
            for dx in range(6):
                if x + dx < 16 and new[r, x + dx] == 2:
                    en += 1
    d = -0.5 + wadj + wdiag + pit + en - 100 * landed
    return d, dict(wadj=wadj, wdiag=wdiag, landed=landed, pit=pit, en=en)


if __name__ == "__main__":
    w = dict(np.load(sys.argv[1]))
    for call in sys.argv[2:]:
        maps, idx, t = stacks_from_trace(f"log/calls/{call}/trace.npz")
        q, h = run_forward(w, maps)
        dq = q[:, 1] - q[:, 0]
        ref = np.array([rules(m)[0] for m in maps])
        print(f"call {call}: {len(maps)} stacks | max |network - rules| = {np.abs(dq - ref).max():.4f} | "
              f"jump decisions {int((dq > 0).sum())} | hidden units ever active {int((h > 0).any(0).sum())}")
        names = ["wadj", "wdiag", "landed", "pit", "en"]
        tot = {k: 0 for k in names}
        for m in maps:
            r = rules(m)[1]
            for k in names:
                tot[k] += r[k] > 0
        print("   stacks where each rule is on:", tot)
