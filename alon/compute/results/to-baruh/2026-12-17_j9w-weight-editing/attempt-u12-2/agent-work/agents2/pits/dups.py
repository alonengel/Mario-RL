"""Where do the trajectories of the same episode index diverge between calls 000/001/002?"""
import numpy as np

from common import trace

T = {c: trace(c) for c in (0, 1, 2)}


def seq(c, e):
    t = T[c]
    m = t["episode"] == e
    return t["x_before"][m], t["action"][m]


for e in range(30):
    s = [seq(c, e) for c in (0, 1, 2)]
    out = []
    for a, b in ((0, 1), (1, 2)):
        xa, aa = s[a]
        xb, ab = s[b]
        n = min(len(xa), len(xb))
        same = (xa[:n] == xb[:n]) & (aa[:n] == ab[:n])
        div = n if same.all() else int(np.argmin(same))
        tag = "IDENTICAL" if (div == n and len(xa) == len(xb)) else f"diverge at idx {div} x {xa[min(div, len(xa) - 1)]}"
        out.append(f"{a}-{b}: max {xa.max()}/{xb.max()} {tag}")
    print(e, " | ".join(out))
