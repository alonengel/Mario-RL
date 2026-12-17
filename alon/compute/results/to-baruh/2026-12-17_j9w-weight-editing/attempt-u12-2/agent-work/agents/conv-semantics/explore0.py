"""Basic exploration: data shapes, pixel value histogram, hidden unit activity, dead units."""
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
for k in t.files:
    print(k, t[k].shape, t[k].dtype)
pic = t["picture"]
vals, cnts = np.unique(pic[:200], return_counts=True)
order = np.argsort(-cnts)[:25]
print("most common pixel values (first 200 pics):", [(int(vals[i]), int(cnts[i])) for i in order])
H = t["hidden"].astype(np.float32)
act = (H > 0)
frac = act.mean(0)
print("active units:", int((frac > 0).sum()), "dead:", int((frac == 0).sum()))
alive = np.flatnonzero(frac > 0)
print("alive units and active fraction:")
for h in alive:
    print(f"  {h:3d} frac {frac[h]:.3f} mean_nz {H[act[:, h], h].mean():6.2f} max {H[:, h].max():6.2f}")
dead = np.flatnonzero(frac == 0)
np.save(Path(__file__).parent / "dead_units.npy", dead)
print("dead list:", dead.tolist())
