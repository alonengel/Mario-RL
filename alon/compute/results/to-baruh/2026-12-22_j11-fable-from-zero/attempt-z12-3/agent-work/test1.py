"""Check that a hand-written network computes the rules of ref1.py, on made-up maps (static pictures,
not a game) and, if given, on the recorded maps of a scoring call.
    python work/test1.py work/try1.npz [log/calls/000/trace.npz]
"""
import importlib
import sys

import numpy as np
import torch

sys.path.insert(0, "work")
sys.path.insert(0, ".")
from mario_tool import forward  # noqa: E402

ref = importlib.import_module(sys.argv[3] if (__name__ == "__main__" and len(sys.argv) > 3) else "ref1")
ROWS, COLS = 13, 16


def random_scene(rng):
    """4 maps: ground with holes, some blocks, some enemies, a Mario whose row drifts by at most 1."""
    base = np.zeros((ROWS, COLS), np.uint8)
    base[11:] = 1
    for _ in range(rng.integers(0, 3)):                      # pits
        c = rng.integers(0, COLS - 2)
        base[11:, c:c + rng.integers(1, 4)] = 0
    for _ in range(rng.integers(0, 5)):                      # pipes / stairs
        c, h = rng.integers(0, COLS), rng.integers(1, 6)
        base[11 - h:11, c:c + rng.integers(1, 3)] = 1
    for _ in range(rng.integers(0, 6)):                      # floating blocks
        base[rng.integers(2, 10), rng.integers(0, COLS)] = 1
    r = int(rng.integers(0, 12))
    c = int(rng.integers(0, COLS))
    big = rng.random() < 0.2
    maps = []
    path = []
    for f in range(4):
        path.append((r, c))
        r = int(np.clip(r + rng.integers(-1, 2), 0, 11))
        c = int(np.clip(c + rng.integers(-1, 2), 0, COLS - 1))
    if rng.random() < 0.5:                                   # often: standing still for the last frames
        k = rng.integers(1, 4)
        for f in range(4 - k, 4):
            path[f] = (path[3 - k][0], path[f][1])
    if rng.random() < 0.6:                                   # often: put him on top of something
        rr, cc = path[3]
        col = base[:, cc]
        below = [x for x in range(rr + 1, ROWS) if col[x] == 1]
        if below:
            d = below[0] - 1 - rr
            path = [(int(np.clip(p[0] + d, 0, 11)), p[1]) for p in path]
    for f in range(4):
        m = base.copy()
        for _ in range(rng.integers(0, 5)):                  # enemies, only into empty cells
            er, ec = rng.integers(0, ROWS), rng.integers(0, COLS)
            if m[er, ec] == 0:
                m[er, ec] = 2
        rr, cc = path[f]
        if rng.random() < 0.5:                               # enemy close ahead in Mario's row
            ec = cc + rng.integers(1, 6)
            er = rr + rng.integers(0, 2)
            if ec < COLS and er < ROWS and m[er, ec] == 0:
                m[er, ec] = 2
        m[rr, cc] = 3
        if big and rr > 0:
            m[rr - 1, cc] = 3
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


if __name__ == "__main__":
    w = dict(np.load(sys.argv[1]))
    rng = np.random.default_rng(0)
    maps = np.stack([random_scene(rng) for _ in range(20000)])
    bad = check(w, maps, "made-up maps")
    if len(sys.argv) > 2 and sys.argv[2] != "-":
        t = np.load(sys.argv[2])
        pic, ep = t["picture"], t["episode"]
        stack = []
        for i in range(len(pic)):                            # rebuild the 4-map input from the newest maps
            j = [max(k, 0) if ep[max(k, 0)] == ep[i] else i for k in (i - 3, i - 2, i - 1, i)]
            for a in range(2, -1, -1):                       # frames before the episode's first row: repeat
                if ep[j[a]] != ep[i]:
                    j[a] = j[a + 1]
            stack.append(pic[j])
        bad += check(w, np.stack(stack), "recorded maps")
    print("OK" if bad == 0 else "FAILED")
