"""goomba1: AUC of single conv features for DESC_low vs RISE_low and DESC_low vs GROUND (statistics for understanding)."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
F = np.load(ROOT / "work" / "cache" / "feat000.npz")
feat = F["feat"]
S = np.load(OUT / "convsep.npz")
D, R, G = S["D"], S["R"], S["G"]
fD = feat[D].astype(np.float32); fR = feat[R].astype(np.float32); fG = feat[G].astype(np.float32)


def auc_cols(a, b):
    # AUC P(a > b) per column via pairwise comparison (small n)
    gt = (a[:, None, :] > b[None, :, :]).mean((0, 1))
    eq = (a[:, None, :] == b[None, :, :]).mean((0, 1))
    return gt + 0.5 * eq


aDR = auc_cols(fD, fR)
aDG = auc_cols(fD, fG)
both = np.minimum(aDR, aDG)
o = np.argsort(-both)
print("feature (c,r,col) | AUC D>R  AUC D>G | mean D R G | frac>0 D R G")
for k in o[:15]:
    c, r, cc = k // 49, (k % 49) // 7, k % 7
    print(f"{k:4d} ({c:2d},{r},{cc}) | {aDR[k]:.3f} {aDG[k]:.3f} | {fD[:, k].mean():6.2f} {fR[:, k].mean():6.2f} {fG[:, k].mean():6.2f} | "
          f"{(fD[:, k] > 0).mean():.2f} {(fR[:, k] > 0).mean():.2f} {(fG[:, k] > 0).mean():.2f}")
o = np.argsort(aDR)
print("\nmost RISE-specific (AUC D>R low):")
for k in o[:8]:
    c, r, cc = k // 49, (k % 49) // 7, k % 7
    print(f"{k:4d} ({c:2d},{r},{cc}) | {aDR[k]:.3f} {aDG[k]:.3f} | {fD[:, k].mean():6.2f} {fR[:, k].mean():6.2f} {fG[:, k].mean():6.2f}")
