"""Show each game's decisions around pipe 2 / pipe 3 with Mario's tracked height (from the pipe3-units tracker).
python pipe2top.py CALL [XMIN XMAX]"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHORT = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
call = int(sys.argv[1])
xmin, xmax = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (560, 740)
t = np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz")
tr = np.load(ROOT / "work" / "agents2" / "pipe3-units" / f"track{call:03d}.npz")
r = np.load(ROOT / "log" / "calls" / f"{call:03d}" / "result.json".replace(".json", ".json"), allow_pickle=True) if False else None
import json
res = json.loads((ROOT / "log" / "calls" / f"{call:03d}" / "result.json").read_text())
ep, x, act, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
h = tr["height"]
for e in np.unique(ep):
    m = np.flatnonzero((ep == e) & (x >= xmin) & (x <= xmax))
    if len(m) == 0:
        continue
    # skip long static waits: print at most 40 decisions
    parts = []
    for i in m[:40]:
        hh = "?" if np.isnan(h[i]) else f"{h[i]:.0f}"
        parts.append(f"{x[i]}/{hh}:{SHORT[act[i]]}{'*' if rnd[i] else ''}")
    print(f"ep {e:2d} (max {res['episodes'][e]['max_x']}): " + " ".join(parts))
