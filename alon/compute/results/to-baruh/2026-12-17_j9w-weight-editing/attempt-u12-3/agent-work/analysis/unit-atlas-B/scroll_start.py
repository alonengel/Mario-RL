"""At which x does the screen start to scroll? (ground rows 74..83 change between consecutive pictures only when scrolling)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import numpy as np  # noqa: E402

from common import load_trace, stack_index  # noqa: E402

t, res = load_trace(0)
ep, x, pics = t["episode"], t["x_before"].astype(int), t["picture"]
H = t["hidden"].astype(np.float32)
_, valid, pos = stack_index(t)
first_scroll_x = []
for e in range(30):
    rr = np.flatnonzero(ep == e)
    g = np.abs(pics[rr[1:], 74:84].astype(np.int16) - pics[rr[:-1], 74:84].astype(np.int16)).mean((1, 2))
    k = np.flatnonzero(g > 2)
    if len(k):
        first_scroll_x.append((e, int(x[rr[k[0]]]), int(x[rr[k[0] + 1]]), int(k[0])))
print("episode, x before first scrolling pair, x after, pos:", first_scroll_x)
# unit 397 activation vs x for the first 40 rows of a few episodes
for e in [10, 2, 22, 26]:
    rr = np.flatnonzero(ep == e)[:30]
    print(e, " ".join(f"{x[i]}:{H[i, 397]:.0f}" for i in rr))
