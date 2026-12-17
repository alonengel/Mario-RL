"""A-button timing statistics in the pipe zone (x 540..960), excluding the hop loops at the left screen edge
(x 611-613 on pipe 2, 812-818): fresh A presses on the ground vs in the air; landings with A held vs released.
python work/analysis/pipe-zone/astats.py"""
import numpy as np

from jumps import standing
from pz import HAS_A, HERE, load_trace

t, res = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
X, A, R, E = t["x_before"], t["action"], t["random"], t["episode"]
top = mp["top"]
ground = air = unk = 0
ground_pol = air_pol = 0
land_held = land_free = 0
land_rows = []
for e in range(30):
    rows = np.flatnonzero(E == e)
    for k in range(1, len(rows)):
        i, j = rows[k], rows[k - 1]
        x = int(X[i])
        if not (540 <= x <= 960) or (611 <= x <= 613) or (812 <= x <= 818):
            continue
        if HAS_A[A[i]] and not HAS_A[A[j]]:
            st = standing(x, top[i])
            if st is None:
                unk += 1
            elif st:
                ground += 1
                ground_pol += not R[i]
            else:
                air += 1
                air_pol += not R[i]
        # landing on flat ground: previous decision airborne (top <= 62), now standing (top >= 65)
        if np.isfinite(top[i]) and np.isfinite(top[j]) and top[j] <= 62 and top[i] >= 65:
            # A state relevant for the next jump: was A held during the decision before landing AND at landing?
            held = HAS_A[A[i]] and HAS_A[A[j]]
            land_held += held
            land_free += not held
            land_rows.append((e, k, x, held))
print(f"fresh A presses in zone: on ground {ground} (policy {ground_pol}), in the air {air} (policy {air_pol}), unknown {unk}")
print(f"landings on flat ground: {land_held + land_free}; A held through landing {land_held}, A released at/before landing {land_free}")
# After a landing with A held, how many decisions until the next fresh press on the ground?
waits = []
for e, k, x, held in land_rows:
    if not held:
        continue
    rows = np.flatnonzero(E == e)
    for q in range(k + 1, min(len(rows), k + 400)):
        i, j = rows[q], rows[q - 1]
        if HAS_A[A[i]] and not HAS_A[A[j]]:
            waits.append(q - k)
            break
print("decisions from an A-held landing to the next fresh press: median", np.median(waits), "p75", np.percentile(waits, 75),
      "n", len(waits))
