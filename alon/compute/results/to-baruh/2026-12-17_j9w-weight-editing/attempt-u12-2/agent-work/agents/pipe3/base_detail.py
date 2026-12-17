"""Detail of the pipe-base / stuck states: deficit of R+A (Q[best]-Q[Ra]) and activation of stuck units, per region.
Also the activation distribution of these units in the first-approach states and elsewhere."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fa = np.load(ROOT / "work" / "agents" / "pipe3" / "firstpass.npy")
x, ep, step, act, rnd, q = t["x_before"], t["episode"], t["step"], t["action"], t["random"], t["q"]
H = t["hidden"].astype(np.float32)
h = ph["h"]
units = [349, 322, 367, 379, 432, 137, 463]
regions = {
    "BASE3 (717-723,h<4)": (x >= 717) & (x <= 723) & (h < 4),
    "GAP ground 640-716": (x >= 640) & (x <= 716) & (h < 4),
    "TOP2 (609-614)": (x >= 609) & (x <= 614),
    "BASE2 (590-595)": (x >= 590) & (x <= 595),
    "BASE4 (893-899)": (x >= 893) & (x <= 899),
    "x<560 all": x < 560,
    "first approach": fa,
    "x>760 not BASE4": (x > 760) & ~((x >= 893) & (x <= 899)),
}
for name, m in regions.items():
    mm = m & ~rnd
    dRa = q[mm].max(1) - q[mm, 2]
    dRb = q[mm].max(1) - q[mm, 3]
    print(f"{name:22s} n={mm.sum():5d}  Q[best]-Q[Ra]: mean {dRa.mean():5.2f} p90 {np.percentile(dRa, 90):5.2f} max {dRa.max():6.2f} | "
          f"Q[best]-Q[Rb] mean {dRb.mean():5.2f} | maxQ mean {q[mm].max(1).mean():6.1f}")
    print("      unit act mean/p10/p90: " + "  ".join(f"{u}:{H[mm, u].mean():.1f}/{np.percentile(H[mm, u], 10):.1f}/{np.percentile(H[mm, u], 90):.1f}" for u in units))
