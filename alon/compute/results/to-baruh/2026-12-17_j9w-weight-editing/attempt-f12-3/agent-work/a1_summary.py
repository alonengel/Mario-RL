"""Summary of a scoring call: where games end, what actions are used, where Mario stalls."""
import sys
import numpy as np
from lib import load_call, episodes, ACT

np.set_printoptions(precision=2, suppress=True, linewidth=220)
call = int(sys.argv[1])
tr, res = load_call(call)
print("score", res["score"], "median", res["median"], "max", res["max"], "finished", res["finished_level"])
x, a, rnd, q = tr["x_before"], tr["action"], tr["random"], tr["q"]
print("rows", len(x), "random frac", rnd.mean())
print("action histogram (all):", {ACT[i]: int((a == i).sum()) for i in range(12)})
gre = a[~rnd]
print("action histogram (greedy):", {ACT[i]: int((gre == i).sum()) for i in range(12)})
print()
for (ep, sl), r in zip(episodes(tr), res["episodes"]):
    xs, as_, rn = x[sl], a[sl], rnd[sl]
    n = len(xs)
    # last 12 decisions
    tail = " ".join(f"{int(xx)}:{ACT[aa]}{'*' if rr else ''}" for xx, aa, rr in zip(xs[-10:], as_[-10:], rn[-10:]))
    # stall: longest run of decisions within a 16-px window
    best, j = 0, 0
    bx = 0
    for i in range(n):
        while xs[i] - xs[j] > 8 or xs[j] - xs[i] > 8:
            j += 1
        if i - j + 1 > best:
            best, bx = i - j + 1, int(xs[i])
    print(f"ep {ep:2d} start {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']:10s} last_x {int(xs[-1]):4d} longest_stall {best:4d} at x~{bx:4d}")
    print("      tail:", tail)
