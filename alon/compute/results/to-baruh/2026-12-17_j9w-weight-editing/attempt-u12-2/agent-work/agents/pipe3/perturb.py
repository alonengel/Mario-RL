"""Perturbation analysis (understanding only): for takeoff states (since_ground==1, rising, first approach in the gap),
recompute conv features with the 'ground' frame t-1 replaced by frame t (Mario in the air), and list the features
that drop the most (= features driven by 'Mario on the ground in frame t-1'). Then show those features' values in
late-descent and landing states."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from mario_tool import read_npz  # noqa: E402  (only to read weights)

t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
ph = np.load(ROOT / "work" / "agents" / "pipe3" / "phases.npz")
fz = np.load(ROOT / "work" / "cache" / "feat000.npz")
idx, exact = fz["idx"], fz["exact"]
FC = fz["feat"].astype(np.float32)
w = read_npz(ROOT / "base.npz")
tw = {k: torch.from_numpy(np.asarray(v).copy()) for k, v in w.items()}
pic = t["picture"]
x = t["x_before"]
h, hprev, sg = ph["h"], ph["hprev"], ph["since_ground"]
dh = h - hprev


def conv_feats(stacks):
    xx = torch.from_numpy(stacks).float().div_(255.0)
    with torch.no_grad():
        xx = Fn.relu(Fn.conv2d(xx, tw["0.weight"], tw["0.bias"], stride=4))
        xx = Fn.relu(Fn.conv2d(xx, tw["2.weight"], tw["2.bias"], stride=2))
        xx = Fn.relu(Fn.conv2d(xx, tw["4.weight"], tw["4.bias"])).flatten(1)
    return xx.numpy()


reg = exact & (x >= 640) & (x <= 721) & np.isfinite(h)
TO = np.flatnonzero(reg & (sg == 1) & (dh > 3))
orig = pic[idx[TO]]  # (n,4,84,84)
mod = orig.copy()
mod[:, 2] = orig[:, 3]  # frame t-1 := frame t
f0 = conv_feats(orig)
f1 = conv_feats(mod)
drop = (f0 - f1).mean(0)
LD = reg & (dh < -3) & (h >= 4) & (h <= 30)
LAND = reg & (h < 4) & (hprev >= 4)
print("TO states:", len(TO), " LD", LD.sum(), " LAND", LAND.sum())
print("features most reduced when frame t-1 (Mario on ground) is replaced by frame t (Mario in air):")
for f in np.argsort(-drop)[:20]:
    c, r, cc = f // 49, (f % 49) // 7, f % 7
    print(f"  feat {f:4d} (ch {c:2d}, r {r}, c {cc}): TO orig {f0[:, f].mean():5.2f} -> mod {f1[:, f].mean():5.2f} | LD mean {FC[LD, f].mean():5.2f} "
          f"(P>0.3 {(FC[LD, f] > 0.3).mean():.2f}) LAND {FC[LAND, f].mean():5.2f} | TO P>0.3 {(f0[:, f] > 0.3).mean():.2f} | all mean {FC[exact, f].mean():.2f}")
np.save(ROOT / "work" / "agents" / "pipe3" / "perturb_drop.npy", drop)
