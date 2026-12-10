"""Summary of a scoring call's trace: where the games end and what the network did just before.
usage: a2_trace.py CALL [tail]"""
import json
import sys

import numpy as np

call = int(sys.argv[1])
tail = int(sys.argv[2]) if len(sys.argv) > 2 else 25
folder = f"log/calls/{call:03d}"
res = json.load(open(f"{folder}/result.json"))
t = np.load(f"{folder}/trace.npz")
ep, st, x, q, act, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
print("rows", len(ep), "jump fraction %.3f" % act.mean(), "mean Q1-Q0 %.3f" % (q[:, 1] - q[:, 0]).mean())
for r in res["episodes"]:
    m = ep == r["episode"]
    xs, a, rr, qq = x[m], act[m], rnd[m], q[m]
    print(f"\nep {r['episode']:2d} start_steps {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']:10s} "
          f"last_x {xs[-1]} jumpfrac {a.mean():.2f}")
    n = min(tail, len(xs))
    print("   x   :", " ".join(f"{v:4d}" for v in xs[-n:]))
    print("   act :", " ".join(f"{'J' if v else '.':>4s}" for v in a[-n:]))
    print("   rnd :", " ".join(f"{'r' if v else ' ':>4s}" for v in rr[-n:]))
    print("   dq  :", " ".join(f"{v:4.1f}" for v in (qq[-n:, 1] - qq[-n:, 0])))
