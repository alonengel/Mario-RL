"""For a candidate edit, list every recorded decision of the G1-death episodes (x < 310) whose greedy action changes.
Only the FIRST change of an episode is a valid counterfactual (later observations would differ), except that changes
of A while falling do not alter the trajectory before the landing.
Usage: python work/analysis/enemies/replay_g1eps.py EDIT"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base, stack_index, obs_for, qh, NAMES  # noqa: E402
from replay import EDITS  # noqa: E402

name = sys.argv[1]
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
sidx = stack_index(tr)
eps = [0, 7, 8, 11, 16, 27, 29]
rows = np.array([i for i in np.flatnonzero(np.isin(tr["episode"], eps) & (tr["x_before"] < 310)) if (sidx[i] >= 0).all()])
w = {k: v.copy() for k, v in base().items()}
w = EDITS[name](w)
q1, _ = qh(w, obs_for(tr, rows))
g0 = tr["q"][rows].argmax(1)
g1 = q1.argmax(1)
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
for e in eps:
    m = np.flatnonzero(tr["episode"][rows] == e)
    ch = [k for k in m if g0[k] != g1[k]]
    out = []
    for k in ch:
        i = rows[k]
        st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
        out.append(f"st {tr['step'][i]} x {tr['x_before'][i]} {st}{z['mario_row_bottom'][i]} {NAMES[g0[k]]}->{NAMES[g1[k]]}"
                   f"{' (recorded ' + NAMES[tr['action'][i]] + '*)' if tr['random'][i] else ''}")
    print(f"ep {e}: " + ("; ".join(out) if out else "no change"))
