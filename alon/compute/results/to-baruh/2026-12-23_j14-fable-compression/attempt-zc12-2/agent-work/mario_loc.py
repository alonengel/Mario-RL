"""Find Mario in an 84x84 picture with a hand-written rule (used only to label recorded pictures for statistics).

Signature in one column: a bright face pixel (>= 147) with a dark hat pixel (<= 132) 1-2 rows above and a dark body pixel
(<= 112) 1-2 rows below.  Returns candidates (row of the face pixel, column).
"""
import numpy as np


def candidates(p, c0=3, c1=56, r0=12, r1=72):
    p = p.astype(np.int32)
    out = []
    for r in range(r0, r1):
        for c in range(c0, c1):
            if p[r, c] < 147 or p[r, c] > 190:
                continue
            up = p[max(r - 2, 0):r, c]
            dn = p[r + 1:r + 3, c]
            if up.size and dn.size and up.min() <= 132 and dn.min() <= 112:
                out.append((r, c))
    return out
