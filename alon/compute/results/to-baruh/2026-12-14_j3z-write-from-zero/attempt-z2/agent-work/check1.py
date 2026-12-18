"""Check that work/try1.npz computes the rules of design 1.
(1) on the recorded maps of the baseline call, (2) on made-up maps that exercise every rule.
The reference below is written directly from the rules (booleans), not from the weights."""
import sys

import numpy as np
import torch

sys.path.insert(0, "work")
sys.path.insert(0, ".")
from mario_tool import forward
from netlib import stacks_from_trace

MR, MC = range(0, 11), range(2, 13)


def ref(stack):
    """-> (press, hold) booleans for one (4,13,16) stack"""
    S, E = stack[3] == 1, stack[3] == 2
    M0, M1, M2, M3 = (stack[3 - k] == 3 for k in range(4))
    ys, xs = np.nonzero(M0)
    if len(ys) == 0:
        return False, False
    r = int(ys.max())
    c = int(xs[ys.argmax()])
    if r not in MR or c not in MC:
        return False, False

    def at(a, y, x):
        return bool(a[y, x]) if 0 <= y < 13 and 0 <= x < 16 else False

    def near(a, y):
        return any(at(a, y, c + d) for d in (-1, 0, 1))

    def pit(x):
        return 0 <= x < 16 and not S[12, x] and not S[11, x]

    below = at(S, r + 1, c)
    gj = below and near(M1, r) and not near(M2, r + 1) and not near(M3, r + 1)
    ah = (not below) and (near(M1, r + 1) or near(M2, r + 1))
    press = gj and (at(S, r, c + 1) or at(E, r, c + 1) or at(E, r, c + 2) or pit(c + 1))
    enemy_box = any(at(E, r + dr, c + dc) for dr in range(5) for dc in range(4))
    high_wall = at(S, r + 1, c + 1) and not at(S, r + 2, c)
    hold = ah and (at(S, r, c + 1) or high_wall or pit(c) or pit(c + 1) or enemy_box)
    return press, hold


def net_actions(w, stacks):
    tw = {k: torch.from_numpy(v) for k, v in w.items()}
    with torch.no_grad():
        q, h = forward(tw, torch.from_numpy(stacks.astype(np.uint8)))
    return (q[:, 1] > q[:, 0]).numpy(), q.numpy(), h.numpy()


def synthetic(rng, n, big=False):
    out = np.zeros((n, 4, 13, 16), np.uint8)
    for i in range(n):
        g = np.zeros((13, 16), np.uint8)
        g[11:, :] = 1
        if rng.random() < 0.5:                      # a pit
            a = int(rng.integers(0, 15)); g[11:, a:a + int(rng.integers(1, 4))] = 0
        for _ in range(int(rng.integers(0, 4))):    # walls / pipes / steps / floating blocks
            x, h = int(rng.integers(0, 16)), int(rng.integers(1, 6))
            if rng.random() < 0.7:
                g[11 - h:11, x:x + int(rng.integers(1, 3))] = 1
            else:
                g[int(rng.integers(2, 10)), x:x + int(rng.integers(1, 5))] = 1
        r = int(rng.integers(0, 11)); c = int(rng.integers(1, 14))
        if rng.random() < 0.6:                      # put Mario on top of something in his column
            col = np.nonzero(g[:, c])[0]
            if len(col):
                r = max(0, int(col.min()) - 1)
        rows = [r]
        for _ in range(3):                          # older frames: same row or +-1, col +-1
            rows.append(int(np.clip(rows[-1] + rng.integers(-1, 2), 0, 12)))
        cols = [c] + [int(np.clip(c + rng.integers(-1, 2), 0, 15)) for _ in range(3)]
        for k in range(4):                          # k = decisions ago
            f = g.copy()
            for _ in range(int(rng.integers(0, 3))):
                ey, ex = int(np.clip(r + rng.integers(-2, 6), 0, 12)), int(np.clip(c + rng.integers(-2, 6), 0, 15))
                if f[ey, ex] == 0:
                    f[ey, ex] = 2
            f[rows[k], cols[k]] = 3
            if big and rows[k] > 0:
                f[rows[k] - 1, cols[k]] = 3
            out[i, 3 - k] = f
    return out


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "work/try1.npz"
    w = dict(np.load(path))
    idx, stacks, t = stacks_from_trace("log/calls/000/trace.npz")
    a, q, h = net_actions(w, stacks)
    r = np.array([ref(s) for s in stacks])
    want = r[:, 0] | r[:, 1]
    print("recorded maps:", len(stacks), "disagree:", int((a != want).sum()), "| press", int(r[:, 0].sum()), "hold", int(r[:, 1].sum()))
    rng = np.random.default_rng(0)
    for big in (False, True):
        syn = synthetic(rng, 20000, big)
        a, q, h = net_actions(w, syn)
        r = np.array([ref(s) for s in syn])
        want = r[:, 0] | r[:, 1]
        print(f"made-up maps (big={big}):", len(syn), "disagree:", int((a != want).sum()), "| press", int(r[:, 0].sum()),
              "hold", int(r[:, 1].sum()), "| q1 values", np.unique(np.round(q[:, 1], 3))[:12])
        bad = np.flatnonzero(a != want)[:3]
        CH = np.array(list(".#eM"))
        for b in bad:
            print("DISAGREE net", a[b], "ref", r[b], "q", q[b])
            for k in range(4):
                print("\n".join("".join(CH[row]) for row in syn[b, k])); print()
