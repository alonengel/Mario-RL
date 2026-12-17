"""Mario's screen x (m), speed and feet row in the x 1030-1110 ground rows of the run-in and braking games."""
import numpy as np

from p5_groups import D, ep_rows
from pitcommon import NAMES, SHORT

for call, e in [(1, 7), (0, 26), (0, 2), (1, 6), (1, 16), (1, 18), (1, 8), (1, 3), (1, 10), (1, 9)]:
    d = D(call)
    s = []
    for i in ep_rows(call, e):
        if 1030 <= d["x"][i] <= 1110:
            s.append(f"{d['x'][i]}:m{d['m'][i]:.0f}:v{d['dx'][i - 1]}:{d['phase'][i]}{d['y'][i]:.0f}:{SHORT[NAMES[d['act'][i]]]}")
    print(f"c{call} e{e:2d}: " + "  ".join(s))
