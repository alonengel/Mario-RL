"""Network 2: place-keyed jump zones for scroll 0 .. 1384 (the part of the level recorded so far)."""
import sys

import numpy as np

sys.path.insert(0, "work")
sys.path.insert(0, ".")
from build import build, ladders, zone_centres, blink_cells, NPC
from placetab import place_model
from scroll import scroll_of
from util import load_trace

base = dict(np.load("base.npz"))
t = load_trace(0)
code = t["hidden"][:, :32].astype(np.float64)
mu = code.mean(0)
V = np.linalg.svd(code - mu, full_matrices=False)[2][:NPC]
np.savez("work/axes2.npz", mu=mu, V=V)

grid, tab, D, cnt = place_model([0])
SMAX = float(grid[cnt > 0].max())

# Zones in scroll coordinates (Mario x = scroll + 115 before the first wall hit, about +120 after pipe 3).
# 'A' = hold right+A+B, 'N' = right+B.  A jump starts at the first decision on the ground inside an A zone
# that follows an N decision.
ZONES = [
    (0, 44, "A"),       # start screen (same code as the screen at pipe 4, where A is needed)
    (44, 170, "N"),     # run
    (170, 238, "A"),    # x 285: hop under the bricks over Goomba 1 (the bricks stop the jump: lands near x 350)
    (238, 262, "N"),    # land, release
    (262, 354, "A"),    # x 377: full jump over pipe 1, lands x 533-545
    (354, 434, "N"),
    (434, 526, "A"),    # x 549: full jump over pipe 2, lands x 705-717 just past Goomba 2
    (526, 598, "N"),
    (598, 624, "A"),    # x 713 .. wall of pipe 3 (scroll 612 there): jump up the wall of pipe 3
    (624, 712, "N"),    # on pipe 3, run off its right end, land around x 815
    (712, 808, "A"),    # x 832: full jump over pipe 4, lands x 988-1000
    (808, 955, "N"),
    (955, 1040, "A"),   # x 1075: jump over pit 1 (late take-off: also a cut jump clears it), lands x 1231-1243
    (1040, 1153, "N"),
    (1153, 1241, "A"),  # x 1273: full jump over pit 2, lands x 1429-1441
    (1241, 1315, "N"),
    (1315, SMAX, "A"),  # x 1435: jump over Goombas 7 and 8 (passes above the brick at x 1504)
]

lo = [-7.5, -5.0, -7.5, -4.0, -10.0, -4.0, -2.0]
hi = [6.5, 11.0, 7.0, 10.0, 5.0, 2.5, 2.5]
knots = ladders(lo, hi)
cs, ys = zone_centres(ZONES, grid, tab, cnt, mu, V)
codes, lab, src_s = blink_cells(cs, ys, grid, tab, D, cnt)
w, info = build(base, mu, V, knots, codes, lab)
print(info, "centres:", len(cs), "cells:", len(lab))
np.savez("work/try2.npz", **w)
np.savez("work/design2.npz", cs=cs, ys=ys)

# ---- check on the recorded pictures of call 0: does the network do what the zone table says?
import torch
from mario_tool import forward

tr = dict(np.load("work/track_000.npz"))
cal = np.load("work/scrollcal.npy")
s = np.maximum(scroll_of(t, tr, phase0=float(cal[0]), sign=float(cal[1])), 0.0)
# the trace stores only the newest picture; rebuild the 4-picture stacks inside every game
pic, ep = t["picture"], t["episode"]
stack = np.zeros((len(pic), 4, 84, 84), np.uint8)
for i in range(len(pic)):
    for k in range(4):
        j = i - (3 - k)
        while j < 0 or ep[j] != ep[i]:
            j += 1
        stack[i, k] = pic[j]
tw = {k: torch.from_numpy(v) for k, v in w.items()}
with torch.no_grad():
    q, hid = forward(tw, torch.from_numpy(stack))
q, hid = q.numpy(), hid.numpy()
# the recorded code must be reproduced (checks the stack rebuild), except at the first decisions of a game
err = np.abs(hid[:, :32] - t["hidden"][:, :32]).max(1)
print("code reproduced within 1e-3 for", float((err < 1e-3).mean()), "of rows")
codes_ok = err < 1e-3
cells = hid[:, 32 + 256: 32 + 256 + info["cells"]]
act = q.argmax(1)
want = np.full(len(s), "?")
for a, b, lab in ZONES:
    want[(s >= a) & (s < b)] = lab
got = np.where(act == 4, "A", "N")
strength = (cells > 0.05).any(1)
print("rows with an active place cell:", float(strength[codes_ok].mean()))
for a, b, lab in ZONES:
    m = codes_ok & (s >= a) & (s < b)
    if m.sum():
        inner = m & (s >= a + 3) & (s < b - 3)
        print(f"zone {a:6.0f}-{b:6.0f} {lab}: rows {m.sum():4d}  agree {float((got[m] == lab).mean()):.3f}"
              f"  agree away from the edges {float((got[inner] == lab).mean()) if inner.sum() else float('nan'):.3f}"
              f"  cell active {float(strength[m].mean()):.3f}")
bad = codes_ok & (got != want)
print("disagreements at scroll:", np.round(s[bad]).astype(int).tolist()[:80])
