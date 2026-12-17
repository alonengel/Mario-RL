"""Overview of every episode's passage through the pipe zone (x 540..940).
python work/analysis/pipe-zone/ov.py [EP ...]"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace  # noqa: E402

t, res = load_trace(0)
ep, x, act, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
eps = [int(a) for a in sys.argv[1:]] or range(30)
for e in eps:
    r = np.flatnonzero(ep == e)
    xe = x[r]
    info = res["episodes"][e]
    inz = np.flatnonzero((xe >= 540) & (xe <= 940))
    print(f"=== ep {e} start {info['start_steps']} len {info['length']} max_x {info['max_x']} end {info['end']}  rows {len(r)}"
          f"  zone rows {len(inz)}" + (f" pos {inz[0]}..{inz[-1]}" if len(inz) else ""))
    if not len(inz):
        continue
    a0, a1 = max(0, inz[0] - 3), min(len(r), inz[-1] + 3)
    out = []
    for p in range(a0, a1):
        i = r[p]
        out.append(f"{p}:{x[i]}:{NAMES[act[i]]}{'*' if rnd[i] else ''}:{q[i].max():.0f}")
    if len(out) > 400:
        out = out[:200] + ["..."] + out[-200:]
    for k in range(0, len(out), 10):
        print("  ".join(out[k:k + 10]))
