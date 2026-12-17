"""goomba1: top-4 actions under the edited network (goomba1_rab122.npz) at selected recorded states."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
N = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
F = np.load(ROOT / "work" / "cache" / "feat000.npz")
w = {k: v.astype(np.float32) for k, v in np.load(ROOT / "work" / "agents" / "goomba1" / "goomba1_rab122.npz").items()}
for e, s in [(0, 44), (16, 46), (16, 47), (8, 41), (27, 41), (7, 30)]:
    i = int(np.flatnonzero((t["episode"] == e) & (t["step"] == s))[0])
    f = F["feat"][i].astype(np.float32)
    h = np.maximum(f @ w["7.weight"].T + w["7.bias"], 0)
    q = h @ w["9.weight"].T + w["9.bias"]
    o = np.argsort(-q)[:4]
    print(e, s, [(N[k], round(float(q[k] - q[o[0]]), 2)) for k in o])
