"""Inspect data structures: labels, loc, trace, features (call 000) and call 001 cache."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import load_trace  # noqa: E402

lab = np.load(ROOT / "work/analysis/jump-phase/labels.npz")
print("labels:", {k: (lab[k].shape, lab[k].dtype) for k in lab.files})
loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
print("loc:", {k: (loc[k].shape, loc[k].dtype) for k in loc.files})
t, res = load_trace(0)
print("trace:", {k: (t[k].shape, t[k].dtype) for k in t})
z = np.load(ROOT / "work/cache/feat_000.npz")
print("feat_000:", {k: (z[k].shape, z[k].dtype) for k in z.files})
z1 = np.load(ROOT / "work/cache/feat_001.npz")
print("feat_001:", {k: (z1[k].shape, z1[k].dtype) for k in z1.files})
t1, res1 = load_trace(1)
print("trace001:", {k: (t1[k].shape, t1[k].dtype) for k in t1})
alive = np.load(ROOT / "work/alive_units.npy")
print("alive:", alive.shape, alive[:10], "...")
ph = lab["phase"]
print("phase counts", np.bincount(ph))
print("land", lab["land"].sum() if "land" in lab.files else None)
m = loc["m"]
y = loc["y"]
print("m stats", np.percentile(m, [0, 5, 25, 50, 75, 95, 100]))
print("y stats", np.percentile(y, [0, 5, 25, 50, 75, 95, 100]))
h, e = np.histogram(m, bins=[-1, 1, 50, 100, 105, 110, 112, 114, 116, 118, 120, 125, 130, 140, 160, 200, 260])
for a, b, c in zip(e[:-1], e[1:], h):
    print(f"  m in [{a},{b}): {c}")
for k in loc.files:
    print(k, loc[k][:5])
