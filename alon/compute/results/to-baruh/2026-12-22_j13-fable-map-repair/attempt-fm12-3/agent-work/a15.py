"""conv3 channels probed with clean synthetic scenes: Mario alone over flat ground, different vertical trajectories.
For every conv3 feature we list its value in each scenario, to find features that are ON only when Mario moves down."""
import numpy as np
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
w = load_w()
W3 = w["3.weight"]
print("conv3 weight on conv1 filter 17 ('falling Mario here'): sum over 3x3, and max entry, per conv3 channel")
s17 = W3[:, 17].sum(axis=(1, 2)); m17 = W3[:, 17].max(axis=(1, 2))
o = np.argsort(-m17)
print("  top by max entry:", [(int(k), round(float(m17[k]), 2), round(float(s17[k]), 2)) for k in o[:12]])

def scene(traj, col=7, ground=True):
    s = np.zeros((4, 13, 16), np.uint8)
    if ground:
        s[:, 11:, :] = 1
    for f in range(4):
        if traj[f] is not None:
            s[f, traj[f], col] = 3
    return s

# trajectories ending at row r (newest), described by offsets of the 3 older frames
TR = {
    "still": (0, 0, 0), "fallA": (-1, -1, -1), "fallB": (-1, -1, 0), "fallC": (-3, -2, -1), "fallD": (-2, -1, -1), "fallE": (-2, -1, 0), "fallF": (-2, -2, -1), "fallG": (-1, 0, 0),
    "riseA": (1, 1, 1), "riseB": (1, 1, 0), "riseC": (3, 2, 1), "riseD": (2, 1, 1), "riseE": (2, 1, 0), "riseG": (1, 0, 0),
}
names = list(TR)
res = {}
for r in range(3, 11):
    S = []
    for n in names:
        o3 = TR[n]
        traj = [min(10, max(0, r + o3[0])), min(10, max(0, r + o3[1])), min(10, max(0, r + o3[2])), r]
        S.append(scene(traj))
    S.append(scene([None] * 4))
    c3, c1 = feats(w, np.stack(S))
    res[r] = c3
np.savez("work/probe_vert.npz", names=np.array(names + ["none"]), **{f"r{r}": v for r, v in res.items()})
# For each ending row r: features (k,R,C) with min over fall scenarios high and max over still/rise/none low
fa = [i for i, n in enumerate(names) if n.startswith("fall")]
nf = [i for i, n in enumerate(names) if not n.startswith("fall")] + [len(names)]
ri = [i for i, n in enumerate(names) if n.startswith("rise")]
nr = [i for i, n in enumerate(names) if not n.startswith("rise")] + [len(names)]
for r in range(3, 11):
    c3 = res[r]
    lo = c3[fa].min(0); hi = c3[nf].max(0)
    score = lo - hi
    idx = np.argsort(-score.ravel())[:8]
    print(f"\nrow {r}: best 'fall-only' features (ch,R,C): min over fall scen / max over non-fall")
    for i in idx:
        k, R, C = np.unravel_index(i, score.shape)
        print(f"   ch {k:2d} cell ({R},{C}) fall-min {lo[k, R, C]:.2f} nonfall-max {hi[k, R, C]:.2f} | per scen: " + " ".join(f"{n}={c3[j, k, R, C]:.1f}" for j, n in enumerate(names)))
    lo = c3[ri].min(0); hi = c3[nr].max(0)
    score = lo - hi
    idx = np.argsort(-score.ravel())[:5]
    print(f"row {r}: best 'rise-only' features")
    for i in idx:
        k, R, C = np.unravel_index(i, score.shape)
        print(f"   ch {k:2d} cell ({R},{C}) rise-min {lo[k, R, C]:.2f} nonrise-max {hi[k, R, C]:.2f} | per scen: " + " ".join(f"{n}={c3[j, k, R, C]:.1f}" for j, n in enumerate(names)))
