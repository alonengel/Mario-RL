"""Find Mario in the recorded pictures (to tell ground from air, rising from falling).
Only reads pictures; no game, no network.

find_mario(p, x) -> (top row, left column) of Mario's sprite in an 84x84 picture, or (-1, -1) when he
is not found (usually he is in front of a hill, bush or other object).
Mario is about 6 columns x 7 rows; standing on the ground his top is at row 65-66.
His column on the screen is not fixed: about 39 to 46 once the screen scrolls.
"""
import numpy as np

SKY = 137


def find_mario(p, x):
    p = p.astype(np.int16)
    dev = np.abs(p - SKY)
    sky = dev < 6
    if x < 115:
        c = int(round(float(x) * 84 / 256))
        cands = range(max(c - 3, 0), min(c + 4, 78))
    else:
        cands = range(33, 50)
    r0 = 15  # skip the HUD rows
    best = (0.0, -1, -1)
    for c0 in cands:
        c1 = c0 + 6
        left = sky[:, max(c0 - 4, 0):max(c0 - 1, 1)].all(axis=1)
        right = sky[:, c1 + 1:c1 + 4].all(axis=1)
        s = np.where(left & right, dev[:, c0:c1].sum(axis=1), 0)[r0:80]
        win = np.convolve(s, np.ones(7), mode="valid")
        k = int(win.argmax())
        if win[k] > best[0]:
            rows = np.flatnonzero(s[k:k + 7] > 12)
            if len(rows):
                best = (float(win[k]), r0 + k + int(rows[0]), c0)
    if best[0] < 150:
        return -1, -1
    return best[1], best[2]


def mario_top(p, x):
    return find_mario(p, x)[0]


def labels(t):
    """top, col, state: 'G' ground / 'U' rising / 'D' falling / 'A' in the air, direction unknown / '?' unknown."""
    pics, x, ep = t["picture"], t["x_before"], t["episode"]
    n = len(x)
    tc = np.array([find_mario(pics[i], x[i]) for i in range(n)])
    top, col = tc[:, 0], tc[:, 1]
    state = np.full(n, "?", dtype="<U1")
    for i in range(n):
        if top[i] >= 64:
            state[i] = "G"
        elif top[i] >= 0:
            state[i] = "A"
            if i > 0 and ep[i - 1] == ep[i] and top[i - 1] >= 0:
                dy = top[i] - top[i - 1]
                if dy <= -2:
                    state[i] = "U"
                elif dy >= 2:
                    state[i] = "D"
    return top, col, state


if __name__ == "__main__":
    import sys

    call, epi, s0, s1 = (int(v) for v in sys.argv[1:5])
    t = np.load(f"log/calls/{call:03d}/trace.npz")
    top, col, state = labels(t)
    print("state counts:", {s: int((state == s).sum()) for s in "GUDA?"})
    print("Mario column histogram (x >= 200):", np.bincount(col[(col >= 0) & (t["x_before"] >= 200)], minlength=52)[30:52].tolist(), "for columns 30..51")
    m = np.flatnonzero((t["episode"] == epi) & (t["step"] >= s0) & (t["step"] < s1))
    for i in m:
        print(f"s{t['step'][i]} x{t['x_before'][i]} {'J' if t['action'][i] else '.'} top {top[i]} col {col[i]} {state[i]}")
    np.savez(f"work/lab_{call:03d}.npz", top=top, col=col, state=state)
