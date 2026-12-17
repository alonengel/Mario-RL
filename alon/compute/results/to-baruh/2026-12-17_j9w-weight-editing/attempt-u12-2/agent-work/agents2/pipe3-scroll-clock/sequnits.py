"""Per arrival (unique, pipes 2-4): sequences k=-2..10 of chosen unit pre-activations (current net).
Usage: sequnits.py 349,463,335 [pipes]"""
import hashlib
import sys

import numpy as np

from common import ME, SHORT, load_call

units = [int(u) for u in sys.argv[1].split(",")]
pipes = [int(p) for p in sys.argv[2].split(",")] if len(sys.argv) > 2 else [3, 4]
seen = set()
for c in (0, 1, 2):
    d = load_call(c, feat=False)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k = g["face"], g["k"]
    ep, st, x, act = d["episode"], d["step"], d["x_before"], d["action"]
    for i in np.flatnonzero(np.isin(face, pipes) & (k == 0)):
        key = hashlib.md5(d["picture"][i].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        rows = np.flatnonzero(ep == ep[i])
        j = np.searchsorted(rows, i)
        out = []
        for q in range(max(0, j - 2), min(len(rows), j + 11)):
            r = rows[q]
            if q - j > 2 and face[r] == 0:
                break
            out.append(f"{q - j}:{SHORT[act[r]]}/h{T['height'][r]:.0f}/" + "/".join(f"{T['zc'][r, u]:.0f}" for u in units))
        print(f"c{c} e{ep[i]} p{face[i]} st{st[i]}  " + " ".join(out))
