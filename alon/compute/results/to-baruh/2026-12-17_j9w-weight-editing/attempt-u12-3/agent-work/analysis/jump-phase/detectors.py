"""Step 5 prep: separation of hand-picked candidate DOWN detectors (single units and simple sums), by regime.
Fraction of rows with score > threshold in DOWN / LAND / UP / GROUND. Thresholds: 0 and the DOWN-row quartiles.
Writes detectors.txt."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
lab = np.load(OUT / "labels.npz")
ph, valid, land = lab["phase"], lab["valid"], lab["land"]
h = t["hidden"].astype(np.float32)
qmax = t["q"].max(1)
CANDS = {
    "u89": [89],
    "u181+u153+u70": [181, 153, 70],
    "u89+u181+u153+u70": [89, 181, 153, 70],
    "LANDgrp 349+367+322+432+137": [349, 367, 322, 432, 137],
}
lines = []


def P(s=""):
    lines.append(s)
    print(s)


for rname, base in (("HIGH (Qmax>20)", valid & (qmax > 20)), ("LOW (Qmax<=20)", valid & (qmax <= 20))):
    G, U, D, Ld = base & (ph == 0), base & (ph == 1), base & (ph == 2), base & land
    P(f"=== {rname}: GROUND {G.sum()} UP {U.sum()} DOWN {D.sum()} LAND {Ld.sum()}")
    for name, us in CANDS.items():
        s = h[:, us].sum(1)
        ths = [0.0] + [round(float(v), 2) for v in np.percentile(s[D], [25, 50, 75])]
        P(f" {name}: mean in DOWN {s[D].mean():.2f}, median {np.median(s[D]):.2f}; mean in UP {s[U].mean():.2f}, "
          f"GROUND {s[G].mean():.2f}")
        for th in sorted(set(ths)):
            P(f"    > {th:6.2f}: DOWN {np.mean(s[D] > th):.2f}  LAND {np.mean(s[Ld] > th):.2f}  UP {np.mean(s[U] > th):.2f}"
              f"  GROUND {np.mean(s[G] > th):.2f}")
(OUT / "detectors.txt").write_text("\n".join(lines), encoding="utf-8")
