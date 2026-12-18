"""Run a network on the maps recorded by a scoring call, to check that it decides what I meant.
(Only a check of the design: nothing is fitted or selected here.)

    replay.py FILE.npz CALL            counts of (recorded action -> this network's action)
    replay.py FILE.npz CALL EP X0 X1   this network's decision at every recorded map of game EP with X0 <= x <= X1
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mario_tool import forward  # noqa: E402
from look import NAMES, draw, load, mario_cell  # noqa: E402


def stacks(t):
    """(N, 4, 13, 16): the 4 newest maps at each recorded decision (the first of a game is repeated)."""
    pic, ep = t["picture"], t["episode"]
    n = len(pic)
    idx = np.arange(n)
    out = np.empty((n, 4, 13, 16), np.uint8)
    for k in range(4):
        j = np.maximum(idx - (3 - k), 0)
        j = np.where(ep[j] == ep, j, -1)
        first = np.array([np.flatnonzero(ep == e)[0] for e in ep]) if k == 0 else first
        j = np.where(j < 0, first, j)
        out[:, k] = pic[j]
    return out


def run(w, maps):
    tw = {k: torch.from_numpy(v) for k, v in w.items()}
    with torch.no_grad():
        q, h = forward(tw, torch.from_numpy(maps))
    return q.numpy(), h.numpy()


if __name__ == "__main__":
    a = sys.argv[1:]
    with np.load(a[0]) as z:
        w = {k: z[k] for k in z.files}
    t, res = load(a[1])
    maps = stacks(t)
    q, h = run(w, maps)
    new = q.argmax(1)
    if len(a) == 2:
        pol = ~t["random"]
        pairs, cnt = np.unique(np.stack([t["action"][pol], new[pol]]), axis=1, return_counts=True)
        for (o, nw), k in zip(pairs.T, cnt):
            print(f"recorded {NAMES[o]:6s} -> now {NAMES[nw]:6s}: {k}")
        print("hidden units active at least once:", int((h > 0).any(0).sum()), "max activation", float(h.max()))
    else:
        ep, x0, x1 = int(a[2]), int(a[3]), int(a[4])
        for i in np.flatnonzero((t["episode"] == ep) & (t["x_before"] >= x0) & (t["x_before"] <= x1)):
            print(f"step {int(t['step'][i]):4d} x {int(t['x_before'][i]):4d} cell {mario_cell(t['picture'][i])} "
                  f"recorded {NAMES[int(t['action'][i])]:6s}{' RND' if t['random'][i] else '    '} now {NAMES[int(new[i])]:6s} "
                  f"q4 {q[i, 4]:.0f} q6 {q[i, 6]:.0f}")
            if "-d" in a:
                print(draw(t["picture"][i]))
