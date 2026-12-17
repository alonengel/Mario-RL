"""Print feet/top/label/action sequences: python labseq.py EP FROM TO"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
L = np.load(OUT / "loc.npz")
lab = np.load(OUT / "labels.npz")
e, a, b = map(int, sys.argv[1:4])
rr = np.flatnonzero(t["episode"] == e)
PH = "GUDA?"
out = []
for p in range(a, min(b, len(rr))):
    i = rr[p]
    out.append(f"{p}:x{t['x_before'][i]}:f{L['y'][i]:.0f}/t{L['top'][i]:.0f}:{PH[lab['phase'][i]]}:{NAMES[t['action'][i]]}"
               + ("*" if t["random"][i] else ""))
for k in range(0, len(out), 6):
    print("  ".join(out[k:k + 6]))
