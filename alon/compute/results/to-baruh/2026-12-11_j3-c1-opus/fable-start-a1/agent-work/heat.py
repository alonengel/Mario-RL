import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
call = sys.argv[1]
t = load_call(call)
w = dict(np.load(f"log/calls/{call}/weights.npz"))
dW = w["9.weight"][1]-w["9.weight"][0]
H = t["hidden"].astype(np.float32); C = H*dW
x = t["x_before"].astype(int)
sd = C.std(0); units = np.argsort(-sd)[:45]
bins = np.arange(0, 2100, 16); xb = np.digitize(x, bins)-1
M = np.zeros((len(units), len(bins)))
for b in range(len(bins)):
    m = xb == b
    if m.sum() > 2: M[:, b] = C[m][:, units].mean(0)
fig, ax = plt.subplots(figsize=(26, 12))
im = ax.imshow(M, aspect="auto", cmap="bwr", vmin=-1.5, vmax=1.5, extent=[0, bins[-1]+16, len(units), 0])
ax.set_yticks(np.arange(len(units))+0.5); ax.set_yticklabels([f"{u} ({dW[u]:+.2f})" for u in units], fontsize=7)
ax.set_xticks(np.arange(0, 2100, 64)); ax.tick_params(axis="x", labelsize=7)
for xx, lab in [(448,"pipe1"),(608,"pipe2"),(736,"pipe3"),(912,"pipe4"),(1104,"pit1"),(1136,""),(1376,"pit2"),(1424,"")]:
    ax.axvline(xx, color="k", lw=0.5); ax.text(xx, -0.3, lab, fontsize=7)
plt.colorbar(im); plt.tight_layout(); plt.savefig(f"work/heat_{call}.png", dpi=70)
# mean d and jump fraction per bin
d = t["q"][:,1]-t["q"][:,0]
for b in range(len(bins)):
    m = xb == b
    if m.sum() > 2: print(bins[b], m.sum(), f"d {d[m].mean():+.2f} sd {d[m].std():.2f} jump {t['action'][m].mean():.2f}")
