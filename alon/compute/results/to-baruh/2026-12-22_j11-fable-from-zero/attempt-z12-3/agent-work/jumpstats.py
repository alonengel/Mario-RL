"""Statistics of the recorded jumps: how long A was held -> how high and how far Mario went.
    python work/jumpstats.py CALL [CALL ...]
Only reads traces (to understand the game's jump).
"""
import sys
from collections import defaultdict

import numpy as np

A_ACTIONS = [2, 4, 5, 7, 9]


def feet(m):
    rr, cc = np.nonzero(m == 3)
    if len(rr) == 0:
        return None
    i = int(np.argmax(rr))
    return int(rr[i]), int(cc[i])


def main(calls):
    groups = defaultdict(list)
    for call in calls:
        t = np.load(f"log/calls/{int(call):03d}/trace.npz")
        ep, pic, x, act = t["episode"], t["picture"], t["x_before"], t["action"]
        for e in np.unique(ep):
            idx = np.flatnonzero(ep == e)
            ft = [feet(pic[i]) for i in idx]
            a = np.isin(act[idx], A_ACTIONS)
            gr = [f is not None and f[0] < 12 and pic[i][f[0] + 1, f[1]] == 1 for f, i in zip(ft, idx)]
            k = 1
            while k < len(idx) - 2:
                # take-off: on the ground now, A pressed now but not in the decision before, one row higher next
                if gr[k] and a[k] and not a[k - 1] and ft[k + 1] is not None and ft[k + 1][0] < ft[k][0]:
                    r0 = ft[k][0]
                    j = k + 1
                    rows, held = [], []
                    while j < len(idx) and ft[j] is not None:
                        rows.append(r0 - ft[j][0])
                        held.append(bool(a[j]))
                        if gr[j] and j + 1 < len(idx) and ft[j + 1] is not None and ft[j + 1][0] == ft[j][0] and j > k + 1:
                            break
                        j += 1
                    if j < len(idx) and ft[j] is not None:
                        n_hold = 1
                        for h in held:
                            if not h:
                                break
                            n_hold += 1
                        dx0 = int(x[idx[k]]) - int(x[idx[k - 1]])
                        groups[n_hold].append((max(rows), j - k, int(x[idx[j]]) - int(x[idx[k]]), rows[-1], dx0,
                                               "".join("A" if h else "-" for h in held), rows, int(e), int(t["step"][idx[k]])))
                    k = j
                else:
                    k += 1
    for n_hold in sorted(groups):
        g = groups[n_hold]
        print(f"A held for the first {n_hold} decisions: {len(g)} jumps")
        for peak, dur, dx, end, dx0, pat, rows, e, s in g[:40]:
            print(f"   ep{e:2d} s{s:4d} speed {dx0:2d}  peak {peak} rows, {dur:2d} decisions, dx {dx:4d}, lands {end:+d}  {pat}  {rows}")


if __name__ == "__main__":
    main(sys.argv[1:])
