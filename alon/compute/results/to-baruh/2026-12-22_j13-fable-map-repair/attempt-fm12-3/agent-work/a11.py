"""conv1 filters probed with Mario alone in empty space: still / falling / rising."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()

def scene(rows, cols=None, base=None):
    """4 frames; Mario at rows[f], cols[f]; base: (13,16) background."""
    s = np.zeros((4, 13, 16), np.uint8) if base is None else np.repeat(base[None], 4, 0).copy()
    cols = cols or [7] * 4
    for f in range(4):
        if rows[f] is not None:
            s[f, rows[f], cols[f]] = 3
    return s

r = 5
scen = {
    "none": [None] * 4,
    "still": [r, r, r, r],
    "fall_a (r-1,r-1,r-1,r)": [r - 1, r - 1, r - 1, r],
    "fall_b (r-1,r-1,r,r)": [r - 1, r - 1, r, r],
    "fall_c (r-3,r-2,r-1,r)": [r - 3, r - 2, r - 1, r],
    "fall_d (r-2,r-1,r-1,r)": [r - 2, r - 1, r - 1, r],
    "fall_e (r-2,r-1,r,r)": [r - 2, r - 1, r, r],
    "rise_a (r+1,r+1,r+1,r)": [r + 1, r + 1, r + 1, r],
    "rise_b (r+1,r+1,r,r)": [r + 1, r + 1, r, r],
    "rise_c (r+3,r+2,r+1,r)": [r + 3, r + 2, r + 1, r],
}
S = np.stack([scene(v) for v in scen.values()])
c3, c1 = feats(w, S)
names = list(scen)
print("conv1 activation at Mario's newest cell (r,7), the cell above (r-1,7) and below (r+1,7), per filter")
for off, lab in [(0, "at Mario"), (-1, "above"), (1, "below")]:
    print(f"\n-- {lab}")
    print("filter:            " + " ".join(f"{f:5d}" for f in range(32)))
    for i, n in enumerate(names):
        print(f"{n:24s}" + " ".join(f"{v:5.2f}" for v in c1[i, :, r + off, 7]))
