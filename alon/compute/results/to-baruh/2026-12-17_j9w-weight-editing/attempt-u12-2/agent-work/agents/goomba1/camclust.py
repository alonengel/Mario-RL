"""goomba1: check that ground rows (75-83) take at most 64 distinct patterns (camera offset mod 64 px)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
pic, x, ep = t["picture"], t["x_before"], t["episode"]
keys = {}
cid = np.zeros(len(pic), np.int64)
for i in range(len(pic)):
    k = pic[i, 75:84, :].tobytes()
    if k not in keys:
        keys[k] = len(keys)
    cid[i] = keys[k]
print("distinct ground patterns:", len(keys))
cnt = np.bincount(cid)
print("cluster sizes (sorted):", sorted(cnt.tolist())[:20], "...", sorted(cnt.tolist())[-5:])
m = x < 400
print("distinct patterns among x<400:", len(np.unique(cid[m])))
np.save(ROOT / "work" / "agents" / "goomba1" / "cid.npy", cid)
