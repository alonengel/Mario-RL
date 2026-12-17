"""List APEX rows (phase 3) with feet/top history."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import NAMES, load_trace, stack_index  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
L = np.load(OUT / "loc.npz")
lab = np.load(OUT / "labels.npz")
_, _, pos = stack_index(t)
ph = lab["phase"]
ep = t["episode"]
idx = np.flatnonzero(ph == 3)
print("APEX rows:", len(idx), "by episode:", {int(e): int(c) for e, c in zip(*np.unique(ep[idx], return_counts=True))})
print("x values:", {int(e): int(c) for e, c in zip(*np.unique(t["x_before"][idx], return_counts=True)) if c >= 3})
for i in idx[:12]:
    h = " ".join(f"{L['y'][j]:.0f}/{L['top'][j]:.0f}" for j in range(i - 3, i + 2))
    print(f"ep {ep[i]} pos {pos[i]} x {t['x_before'][i]} m {L['m'][i]} feet/top i-3..i+1: {h} act {NAMES[t['action'][i]]}")
print("list:" + ",".join(f"{ep[i]}:{pos[i]}" for i in idx[::10][:10]))
