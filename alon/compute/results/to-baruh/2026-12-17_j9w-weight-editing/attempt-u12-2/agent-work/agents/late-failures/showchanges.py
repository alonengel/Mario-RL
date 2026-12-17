"""Show base vs edited greedy action (and Q margins) on chosen episode ranges.
python showchanges.py EDIT.npz EP:FROM:TO [EP:FROM:TO ...]"""
import sys

import numpy as np

from common import load, hidden_from, SHORT, ROOT

d = load(feat=True)
ep, step, x, q, act, rnd = d["ep"], d["step"], d["x"], d["q"], d["act"], d["rnd"]
base = d["w"]
edit = dict(np.load(sys.argv[1]))
top = np.load(ROOT / "work/agents/action-prior/mario_track.npz")["top"]
for spec in sys.argv[2:]:
    e, s0, s1 = map(int, spec.split(":"))
    m = np.flatnonzero((ep == e) & (step >= s0) & (step <= s1))
    f = d["feat"][m].astype(np.float32)
    Hb = np.maximum(f @ base["7.weight"].T + base["7.bias"], 0)
    He = np.maximum(f @ edit["7.weight"].T + edit["7.bias"], 0)
    Qb = Hb @ base["9.weight"].T + base["9.bias"]
    Qe = He @ edit["9.weight"].T + edit["9.bias"]
    print(f"--- ep {e} steps {s0}-{s1}")
    for k, i in enumerate(m):
        ob, oe = np.argsort(-Qb[k]), np.argsort(-Qe[k])
        flag = " <-- changed" if ob[0] != oe[0] else ""
        print(f"  {step[i]:4d} x {x[i]:5d} top {top[i]:3d} played {SHORT[act[i]]:>4s}{'*' if rnd[i] else ' '} | base {SHORT[ob[0]]:>4s} "
              f"(+{Qb[k][ob[0]]-Qb[k][ob[1]]:.2f} over {SHORT[ob[1]]}) | edit {SHORT[oe[0]]:>4s} (+{Qe[k][oe[0]]-Qe[k][oe[1]]:.2f} over {SHORT[oe[1]]}){flag}")
