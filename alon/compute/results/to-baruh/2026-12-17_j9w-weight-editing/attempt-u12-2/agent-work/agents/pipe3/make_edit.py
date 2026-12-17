"""Create an edited weight file from base.npz.  python make_edit.py OUT.npz "9.weight[2,349]+=0.2" ["9.bias[4]+=0.1" ...]
Supported syntax: ARRAY[i,j]+=v, ARRAY[i]+=v, ARRAY[i,j]=v, ARRAY[i]=v, and ARRAY[i,:]=copy:ARRAY2[k,:] (row copy)."""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
w = {k: v.copy() for k, v in dict(np.load(ROOT / "base.npz")).items()}
out = sys.argv[1]
for spec in sys.argv[2:]:
    m = re.fullmatch(r"([0-9a-z.]+)\[([0-9,:]+)\](\+=|=)(.+)", spec.replace(" ", ""))
    if not m:
        raise SystemExit("bad spec " + spec)
    name, idx, op, val = m.groups()
    assert name in ("7.weight", "7.bias", "9.weight", "9.bias"), name
    ix = tuple(slice(None) if s == ":" else int(s) for s in idx.split(","))
    if val.startswith("copy:"):
        m2 = re.fullmatch(r"copy:([0-9a-z.]+)\[([0-9,:]+)\]", val)
        n2, idx2 = m2.groups()
        ix2 = tuple(slice(None) if s == ":" else int(s) for s in idx2.split(","))
        v = w[n2][ix2].copy()
    else:
        v = np.float32(float(val))
    if op == "+=":
        w[name][ix] = (w[name][ix] + v).astype(np.float32)
    else:
        w[name][ix] = np.asarray(v, dtype=np.float32)
for k in w:
    w[k] = w[k].astype(np.float32)
np.savez(ROOT / out, **w)
print("wrote", out)
