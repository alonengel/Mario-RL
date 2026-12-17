"""Pick call-001 rows for a visual check of the two detectors: U3 firing at pipe bases where its column turns R+A+B
into L; U116 firing on ascent decisions 1-2 where its column cuts the jump; U116 firing on true LAND rows.
Prints mont2.py specs (EP:POS:POS)."""
import numpy as np
from syn2 import HERE, HAS_A, load
from s2_detectors import cats  # noqa: F401  (re-runs the s2 tables on import)

d = load(1)
C, uk, _ = cats(d)
z3 = np.load(HERE / "s2_U3_c1.npz")
z116 = np.load(HERE / "s2_U116_c1.npz")
rng = np.random.default_rng(0)


def pick(mask, k):
    js = np.flatnonzero(mask)
    if len(js) > k:
        js = np.sort(rng.choice(js, k, replace=False))
    return " ".join(f"{d['ep'][j]}:{d['pos'][j]}:{d['pos'][j]}" for j in js)


a = d["a_ref"]
print("U3_base_L:", pick(d["atbase"] & z3["ch"] & (a == 4) & (z3["an"] == 6) & (d["ph"] == 0), 6))
print("U116_cut:", pick(C["UP1_4"] & (uk <= 2) & z116["ch"] & HAS_A[a] & ~HAS_A[z116["an"]], 6))
print("U116_land:", pick(C["LAND"] & (z116["z"] > 0), 6))
