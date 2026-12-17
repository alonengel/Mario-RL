"""Build the proposed edited networks (in this folder only) and verify them with mario_tool.forward() on recorded stacks.
STUCK:    unit 255: W7[255,2538]+=1, W7[255,2530]+=1, W7[255,1214]+=1, b7[255]=-12, W9[:,255]=0 except W9[4,255]=2.0
RELEASE2: unit 3:   W7[3,2392]+=1, W7[3,2538]-=0.25, W7[3,2530]-=0.25, W7[3,1214]-=0.25, b7[3]=-2, W9[:,3]=0 except W9[3,3]=2.0"""
import sys
import numpy as np
import torch
from common import ROOT, ME

sys.path.insert(0, str(ROOT))
from mario_tool import forward, read_npz  # forward() only, as allowed

base = read_npz(ROOT / "base.npz")


def stuck(w):
    w["7.weight"][255, [2538, 2530, 1214]] += np.float32(1.0)
    w["7.bias"][255] = np.float32(-12.0)
    w["9.weight"][:, 255] = np.float32(0.0)
    w["9.weight"][4, 255] = np.float32(2.0)


def release2(w):
    w["7.weight"][3, 2392] += np.float32(1.0)
    w["7.weight"][3, [2538, 2530, 1214]] -= np.float32(0.25)
    w["7.bias"][3] = np.float32(-2.0)
    w["9.weight"][:, 3] = np.float32(0.0)
    w["9.weight"][3, 3] = np.float32(2.0)


out = {}
for name, fns in (("cs_stuck", [stuck]), ("cs_stuck_release", [stuck, release2])):
    w = {k: v.copy() for k, v in base.items()}
    for f in fns:
        f(w)
    for k in w:
        assert w[k].dtype == np.float32
    np.savez(ME / f"{name}.npz", **w)
    out[name] = w
    # edit size like mario_tool.diff_of: changed entries and l2 per array
    for k in ("7.weight", "7.bias", "9.weight", "9.bias"):
        dd = w[k].astype(np.float64) - base[k]
        print(f"{name} {k}: changed {int((dd != 0).sum())}, l2 {np.sqrt((dd * dd).sum()):.3f}")
# verify with forward() on recorded 4-frame stacks
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
c = np.load(ROOT / "work" / "cache" / "feat000.npz")
idx, exact = c["idx"], c["exact"]
pic = t["picture"]
rng = np.random.default_rng(1)
sel = np.concatenate([rng.choice(np.flatnonzero(exact & (t["x_before"] >= 600) & (t["x_before"] <= 640)), 200, replace=False),
                      rng.choice(np.flatnonzero(exact & (t["x_before"] < 600)), 200, replace=False),
                      rng.choice(np.flatnonzero(exact & (t["x_before"] > 640)), 200, replace=False)])
xb = torch.from_numpy(pic[idx[sel]])
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
with torch.no_grad():
    q0, _ = forward({k: torch.from_numpy(v) for k, v in base.items()}, xb.clone())
    for name, w in out.items():
        q1, h1 = forward({k: torch.from_numpy(v) for k, v in w.items()}, xb.clone())
        a0, a1 = q0.argmax(1).numpy(), q1.argmax(1).numpy()
        xs = t["x_before"][sel]
        print(f"\n{name}: forward() on 600 recorded stacks: greedy changed {int((a0 != a1).sum())} "
              f"(x600-640: {int(((a0 != a1) & (xs >= 600) & (xs <= 640)).sum())}/200, x<600: {int(((a0 != a1) & (xs < 600)).sum())}/200, x>640: {int(((a0 != a1) & (xs > 640)).sum())}/200)")
        print(f"   unit 255 activation (x600-640) mean {h1[:200, 255].mean():.2f}; unit 3 activation max {h1[:, 3].max():.2f}")
