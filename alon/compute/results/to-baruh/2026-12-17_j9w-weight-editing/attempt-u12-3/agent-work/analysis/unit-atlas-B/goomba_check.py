"""Activity of the atlas units in the first-Goomba zone: last rows of the 7 episodes that died at x 305-313 versus
rows in the same x range (230..320) of episodes that got past."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
import numpy as np  # noqa: E402

from common import NAMES, load_trace, stack_index  # noqa: E402

UNITS = [446, 463, 322, 379, 93, 313, 480, 179, 427, 166, 132, 305, 230, 339, 20, 37, 189, 153, 228, 397, 421, 139]
t, res = load_trace(0)
ep, x, q, act = t["episode"], t["x_before"].astype(int), t["q"], t["action"]
H = t["hidden"].astype(np.float32)
_, valid, pos = stack_index(t)
died = [r["episode"] for r in res["episodes"] if r["end"] == "died" and r["max_x"] <= 320]
print("first-Goomba deaths:", died)
zone = (x >= 230) & (x <= 320)
dead_rows = np.isin(ep, died) & zone
surv_rows = ~np.isin(ep, died) & zone
print("rows in zone: died-episodes", dead_rows.sum(), " survivor-episodes", surv_rows.sum())
# last 6 rows of each death episode
last6 = np.zeros(len(ep), bool)
for e in died:
    rr = np.flatnonzero(ep == e)
    last6[rr[-6:]] = True
print("unit  zone:died  zone:surv  last6(died)  rate_last6  rate_surv")
for u in UNITS:
    h = H[:, u]
    print(f"{u:4d}  {h[dead_rows].mean():9.2f}  {h[surv_rows].mean():9.2f}  {h[last6].mean():11.2f}  "
          f"{(h[last6] > 0).mean():10.2f}  {(h[surv_rows] > 0).mean():9.2f}")
print("\nunit 139 per death episode, last 8 rows (x:h:action):")
for e in died:
    rr = np.flatnonzero(ep == e)[-8:]
    print(e, " ".join(f"{x[i]}:{H[i, 139]:.1f}:{NAMES[act[i]]}" for i in rr))
print("\nunit 139 active rows in survivor episodes within the zone (ep:x:h):")
m = surv_rows & (H[:, 139] > 0)
print(" ".join(f"{ep[i]}:{x[i]}:{H[i, 139]:.1f}" for i in np.flatnonzero(m)))
