"""Where do the stuck loops of the time-limit episodes start? (analysis only)"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import NAMES, load_trace  # noqa: E402

t, res = load_trace(0)
q = t["q"].astype(np.float32)
qmax = q.max(1)
ep = t["episode"]
x = t["x_before"].astype(int)
for r in res["episodes"]:
    e = r["episode"]
    rows = np.flatnonzero(ep == e)
    xe, qe = x[rows], qmax[rows]
    lowfrac = (qe <= 5).mean()
    first_max = np.argmax(xe >= r["max_x"] - 10)
    # first position after which >= 90% of rows are LOW
    lowcum = np.cumsum((qe <= 5)[::-1])[::-1] / np.arange(len(qe), 0, -1)
    k = np.argmax(lowcum >= 0.9) if (lowcum >= 0.9).any() else -1
    print(f"ep {e:2d} {r['end']:10s} len {len(rows):4d} max_x {r['max_x']:4d} lowfrac {lowfrac:.2f} "
          f"first reach max-10 at pos {first_max:4d}  tail>=90%low from pos {k:4d} (x there {xe[k] if k >= 0 else -1}) "
          f"x range after: {xe[k:].min() if k >= 0 else -1}-{xe[k:].max() if k >= 0 else -1}")
