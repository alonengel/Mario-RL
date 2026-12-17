"""Inspect the data files that round-2 analysts produced (read-only)."""
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
files = [
    "log/calls/001/trace.npz",
    "log/calls/001/diff.npz",
    "work/analysis/late-zones/hidden_exact_001.npz",
    "work/analysis/pipe3-zone-v2/hid_001.npz",
    "work/analysis/pipe3-zone-v2/hid_000.npz",
    "work/analysis/pipe3-zone-v2/lab_001.npz",
    "work/analysis/pipe3-zone-v2/lab_000.npz",
    "work/analysis/pipe3-zone-v2/loc_001.npz",
    "work/analysis/landing-detector/labels001.npz",
    "work/analysis/landing-detector/loc001.npz",
    "work/analysis/landing-detector/ld_unit.npz",
    "work/analysis/pit1/hid_c1.npz",
    "work/analysis/pit1/loc_pit.npz",
    "work/analysis/late-zones/loc_001.npz",
    "work/analysis/jump-phase/labels.npz",
    "work/analysis/jump-phase/loc.npz",
    "work/analysis/low-regime/hidden_exact.npz",
    "work/analysis/descent-detector/det_act_000.npz",
    "work/analysis/descent-detector/phase_index.npz",
    "work/analysis/descent-detector/flips_001.npz",
    "work/cache/feat_001.npz",
]
for f in files:
    p = ROOT / f
    if not p.is_file():
        print("MISSING", f)
        continue
    z = np.load(p, allow_pickle=False)
    print(f)
    for k in z.files:
        a = z[k]
        print(f"   {k:12s} {str(a.dtype):8s} {a.shape}  " + (f"{a.ravel()[:6]}" if a.size < 50 or a.ndim == 1 else ""))
for f in ["work/analysis/descent-detector/det_w7row.npy", "work/analysis/descent-detector/det_b7.npy",
          "work/analysis/descent-detector/det_w9col.npy", "work/analysis/landing-detector/ld_w7_row.npy",
          "work/analysis/landing-detector/ld_b7.npy", "work/analysis/landing-detector/ld_w9_col.npy"]:
    a = np.load(ROOT / f)
    nz = np.flatnonzero(a)
    print(f, a.dtype, a.shape, "nonzero", len(nz), (list(zip(nz.tolist(), a.ravel()[nz].round(4).tolist())) if len(nz) < 20 else ""))
