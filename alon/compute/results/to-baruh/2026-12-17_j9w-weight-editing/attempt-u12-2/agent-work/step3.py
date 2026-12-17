"""Step 3 = step 2 + two place-specific jump units for the later part of the level.

PIT (unit 401): h401 = relu(z37 - 4*(f781 + f2692 + f2693) - 13)
    z37 = pre-activation of the network's own "pit close" unit 37; f781/f2692/f2693 = intact-ground features
    (ch15 r6 c4, ch54 r6 c4, ch54 r6 c5), which are exactly 0 when the ground ahead is missing.
    Output: +1.0 to Q[R+A] (keep holding A and steer right while rising), +2.0 to Q[R+A+B] (jump when standing).
PAIR (unit 246): h246 = relu(f114 + f2517 + f2752 + f2778 - 12.5)
    4 conv features that see the brick/block layout when Mario is at x ~1487-1523, where a goomba pair walks down the
    slope after pit 2. Output: +6.0 to Q[R+A+B] (jump over the pair).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from edit_util import ROOT, load, save

w = load(ROOT / "log" / "steps" / "02" / "network.npz")
base = load()

# both units must be dead in every recorded trace so far
for call in (0, 1, 2):
    f = np.load(ROOT / "work" / "cache" / f"feat{call:03d}.npz")["feat"].astype(np.float32)
    for u in (401, 246):
        pre = f @ w["7.weight"][u] + w["7.bias"][u]
        assert pre.max() < 0, (call, u, pre.max())
print("units 401 and 246 are dead in calls 000-002")

# PIT unit 401 (copy of unit 37 from the original network, which steps 1-2 did not touch)
assert np.array_equal(w["7.weight"][37], base["7.weight"][37])
w["7.weight"][401, :] = base["7.weight"][37, :]
for fi in (781, 2692, 2693):
    w["7.weight"][401, fi] -= np.float32(4.0)
w["7.bias"][401] = np.float32(base["7.bias"][37] - 13.0)
w["9.weight"][:, 401] = 0.0
w["9.weight"][2, 401] = np.float32(1.0)  # R+A
w["9.weight"][4, 401] = np.float32(2.0)  # R+A+B

# PAIR unit 246
w["7.weight"][246, :] = 0.0
for fi in (114, 2517, 2752, 2778):
    w["7.weight"][246, fi] = np.float32(1.0)
w["7.bias"][246] = np.float32(-12.5)
w["9.weight"][:, 246] = 0.0
w["9.weight"][4, 246] = np.float32(6.0)  # R+A+B

save(w, ROOT / "work" / "try3.npz")
