"""Read a scoring call's trace (statistics only, to understand the game and the network).
    python work/analyze.py CALL summary
    python work/analyze.py CALL show EPISODE [N_LAST] [FROM_STEP]   ASCII maps of the last decisions
    python work/analyze.py CALL jumps                               statistics of the jumps
"""
import json
import sys

import numpy as np

ACT = ["--", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "D", "U"]


def load(call):
    folder = f"log/calls/{int(call):03d}"
    t = dict(np.load(f"{folder}/trace.npz"))
    res = json.load(open(f"{folder}/result.json"))
    return t, res


def feet(m):
    rr, cc = np.nonzero(m == 3)
    if len(rr) == 0:
        return None
    i = int(np.argmax(rr))
    return int(rr[i]), int(cc[i])


def draw(m):
    return ["".join(".#eM"[v] for v in row) for row in m]


def summary(t, res):
    print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
    ep = t["episode"]
    for r in res["episodes"]:
        idx = np.flatnonzero(ep == r["episode"])
        acts = t["action"][idx]
        rnd = t["random"][idx]
        last = idx[-1]
        f = feet(t["picture"][last])
        print(f"ep {r['episode']:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} "
              f"{r['end']:10s} last_x {int(t['x_before'][last]):4d} feet {f} "
              f"jumps% {100 * np.isin(acts, [2, 4, 5, 7, 9]).mean():.0f} random {int(rnd.sum())}")
    mx = np.array([r["max_x"] for r in res["episodes"]])
    print("max_x sorted:", np.sort(mx).tolist())


def show(t, episode, n_last=12, from_step=None):
    idx = np.flatnonzero(t["episode"] == episode)
    if from_step is not None:
        idx = idx[t["step"][idx] >= from_step][:n_last]
    else:
        idx = idx[-n_last:]
    blocks = []
    for i in idx:
        head = f"s{int(t['step'][i])} x{int(t['x_before'][i])} {ACT[int(t['action'][i])]}{'*' if t['random'][i] else ''}"
        blocks.append([head.ljust(17)] + [s + " " for s in draw(t["picture"][i])])
    per = 6
    for k in range(0, len(blocks), per):
        for line in zip(*blocks[k:k + per]):
            print(" ".join(line))
        print()


def jumps(t):
    """For every take-off: where it started, how far and how high it went (in cells and x)."""
    ep, pic, x, act = t["episode"], t["picture"], t["x_before"], t["action"]
    rows = []
    for e in np.unique(ep):
        idx = np.flatnonzero(ep == e)
        ft = [feet(pic[i]) for i in idx]
        grounded = [f is not None and f[0] < 12 and pic[i][f[0] + 1, f[1]] == 1 for f, i in zip(ft, idx)]
        k = 0
        while k < len(idx) - 1:
            if grounded[k] and ft[k + 1] is not None and ft[k] is not None and ft[k + 1][0] < ft[k][0]:
                j = k + 1
                top = ft[k][0]
                while j < len(idx) and ft[j] is not None and not (grounded[j] and j > k + 1 and ft[j][0] >= ft[j - 1][0]
                                                                   and (j + 1 >= len(idx) or ft[j + 1] is None or ft[j + 1][0] == ft[j][0])):
                    top = min(top, ft[j][0])
                    j += 1
                if j < len(idx) and ft[j] is not None:
                    held = int(np.isin(act[idx[k:j]], [2, 4, 5, 7, 9]).sum())
                    rows.append((int(e), int(t["step"][idx[k]]), int(x[idx[k]]), int(x[idx[j]]) - int(x[idx[k]]),
                                 ft[k][0] - top, ft[j][0] - ft[k][0], j - k, held))
                k = j
            else:
                k += 1
    print("episode step x0 dx rise drop decisions held")
    for r in rows:
        print(*r)


if __name__ == "__main__":
    t, res = load(sys.argv[1])
    cmd = sys.argv[2]
    if cmd == "summary":
        summary(t, res)
    elif cmd == "show":
        show(t, int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 12,
             int(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif cmd == "jumps":
        jumps(t)
