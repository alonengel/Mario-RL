"""Independent check of this area's candidate files: same array names and shapes as base.npz, float32, finite, protected
arrays (0.*, 2.*, 4.*) bit-identical to base.npz, which Linear-7 rows / Linear-9 columns differ from try4, and the edit
size against base (as the tool measures it).
Usage: python work/analysis/pair2/q20_check_cands.py"""
import numpy as np

from q00_lib import HERE, ROOT, load_weights, PROTECTED

base = load_weights(ROOT / "base.npz")
t4 = load_weights(ROOT / "work" / "try4.npz")
for f in sorted(HERE.glob("cand_*.npz")):
    w = load_weights(f)
    ok = set(w) == set(base) and all(w[k].shape == base[k].shape and w[k].dtype == np.float32 for k in base)
    fin = all(np.isfinite(w[k]).all() for k in w)
    prot = all(w[k].tobytes() == base[k].tobytes() for k in PROTECTED)
    rows7 = sorted(set(np.flatnonzero((w["7.weight"] != t4["7.weight"]).any(1)).tolist())
                   | set(np.flatnonzero(w["7.bias"] != t4["7.bias"]).tolist()))
    cols9 = sorted(np.flatnonzero((w["9.weight"] != t4["9.weight"]).any(0)).tolist())
    b9 = bool((w["9.bias"] != t4["9.bias"]).any())
    size = {k: int((w[k] != base[k]).sum()) for k in ("7.weight", "7.bias", "9.weight", "9.bias")}
    print(f"{f.name}: names/shapes/float32 {ok}, finite {fin}, protected identical to base {prot}; vs try4: Linear-7 rows "
          f"{rows7}, 9.weight columns {cols9}, 9.bias changed {b9}; entries differing from base {size}")
