"""Q with and without the enemy (input ablation) for chosen episode steps.
Usage: python work/analysis/enemies/ablate_rows.py EP FROM TO [EP FROM TO ...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES, stack_index, qh, base  # noqa: E402
from enemylib import load_pano, load_objs, erase  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
o, by_row = load_objs()
pano = load_pano()
sidx = stack_index(tr)
w = base()
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
args = list(map(int, sys.argv[1:]))
for t in range(0, len(args), 3):
    e, lo, hi = args[t:t + 3]
    m = np.flatnonzero((tr["episode"] == e) & (tr["step"] >= lo) & (tr["step"] < hi))
    m = m[(sidx[m] >= 0).all(1)]
    obs = tr["picture"][sidx[m]]
    abl = obs.copy()
    bgc = {}
    nch = []
    for k, i in enumerate(m):
        c = 0
        for f in range(4):
            abl[k, f], cc = erase(obs[k, f], sidx[i, f], z, o, by_row, pano, bgc)
            c += cc
        nch.append(c)
    q0, _ = qh(w, obs)
    q1, _ = qh(w, abl)
    print(f"=== ep {e}")
    for k, i in enumerate(m):
        def top(q):
            od = np.argsort(-q)[:3]
            return " ".join(f"{NAMES[a]}={q[a]:6.2f}" for a in od)
        ap0 = q0[k][HA].max() - q0[k][~HA].max()
        ap1 = q1[k][HA].max() - q1[k][~HA].max()
        print(f" st {tr['step'][i]:4d} x {tr['x_before'][i]:4d} {NAMES[tr['action'][i]]:6s}{'*' if tr['random'][i] else ' '} erased {nch[k]:4d}px"
              f" | orig {top(q0[k])} aP {ap0:6.2f} | no enemy {top(q1[k])} aP {ap1:6.2f}")
