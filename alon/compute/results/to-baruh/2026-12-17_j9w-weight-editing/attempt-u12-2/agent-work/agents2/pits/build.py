"""Build pit edits on top of the current network log/steps/02/network.npz.

Unit P (dead unit 401): pre-activation = z37 - 4*(f781 + f2692 + f2693) - 13
   z37 = pre-activation of the network's own pit-approach unit 37 (row copied unchanged),
   f781 = ch15 r6 c4, f2692 = ch54 r6 c4, f2693 = ch54 r6 c5: intact-ground texture right of Mario (0 at every
   recorded pit-edge state, ~1 each on intact ground).
W9 column of P: zero except R+A (action 2) = A_RA and R+A+B (action 4) = A_RAB.
python build.py NAME A_RA A_RAB  -> work/agents2/pits/NAME.npz
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from edit_util import load, save  # noqa: E402

name, a_ra, a_rab = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
P, SRC, T, C = 401, 37, 13.0, 4.0
w = load(ROOT / "log" / "steps" / "02" / "network.npz")
row = w["7.weight"][SRC].astype(np.float64).copy()
for f in (781, 2692, 2693):
    row[f] -= C
w["7.weight"][P] = row.astype(np.float32)
w["7.bias"][P] = np.float32(w["7.bias"][SRC] - T)
w["9.weight"][:, P] = 0.0
w["9.weight"][2, P] = np.float32(a_ra)
w["9.weight"][4, P] = np.float32(a_rab)
save(w, HERE / f"{name}.npz")
print("saved", HERE / f"{name}.npz")
