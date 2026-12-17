"""Compact per-regime table for all 67 alive units: firing rate (% rows with h>0) and mean activation (incl. zeros)
in GROUND / UP / DOWN / LAND rows (rebuilt rows). Writes units_table.txt."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import ROOT, load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
lab = np.load(OUT / "labels.npz")
alive = np.load(ROOT / "work" / "alive_units.npy")
ph, valid, land = lab["phase"], lab["valid"], lab["land"]
h = t["hidden"].astype(np.float32)
qmax = t["q"].max(1)
lines = ["unit | HIGH (Qmax>20): fire% G U D LAND | mean G U D LAND || LOW (Qmax<=20): fire% G U D LAND | mean G U D LAND"]
masks = {}
for rn, rm in (("H", qmax > 20), ("L", qmax <= 20)):
    b = valid & rm
    masks[rn] = [b & (ph == 0), b & (ph == 1), b & (ph == 2), b & land]
for u in alive:
    s = f"{u:4d} |"
    for rn in ("H", "L"):
        fr = [100 * np.mean(h[m, u] > 0) for m in masks[rn]]
        mn = [h[m, u].mean() for m in masks[rn]]
        s += " " + " ".join(f"{v:3.0f}" for v in fr) + " | " + " ".join(f"{v:5.1f}" for v in mn) + (" ||" if rn == "H" else "")
    lines.append(s)
(OUT / "units_table.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
