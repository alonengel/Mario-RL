"""Ground-row static score GS = sum over cols of row-6 features (ch4 + ch38 - ch15 - ch54), per arrival sequence
(T0..T8) and rises at the face; also the same restricted to cols 5-6 (away from Mario at the face)."""
import hashlib

import numpy as np

from common import ME, SHORT, load_call


def gs(feat, cols=range(7)):
    s = 0
    for ch, sg in ((4, 1), (38, 1), (15, -1), (54, -1)):
        s = s + sg * feat[:, [ch * 49 + 42 + c for c in cols]].sum(1)
    return s


seen = set()
for c in (0, 1, 2):
    d = load_call(c)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k = g["face"], g["k"]
    G = gs(d["feat"])
    G56 = gs(d["feat"], (5, 6))
    G04 = gs(d["feat"], (0, 1, 2, 3, 4))
    ep, st, x, act = d["episode"], d["step"], d["x_before"], d["action"]
    for i in np.flatnonzero(((face == 3) | (face == 4)) & (k == 0)):
        key = hashlib.md5(d["picture"][i].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        rows = np.flatnonzero(ep == ep[i])
        j = np.searchsorted(rows, i)
        seq = []
        for q in range(max(0, j - 2), min(len(rows), j + 12)):
            r = rows[q]
            if q > j and face[r] == 0 and q - j > 2:
                break
            seq.append(f"{q - j}:{SHORT[act[r]]}/h{T['height'][r]:.0f}/s{T['scroll'][r]:.0f}/G{G[r]:.0f}|{G56[r]:.0f}")
        print(f"c{c} e{ep[i]} p{face[i]} st{st[i]}: " + " ".join(seq))
