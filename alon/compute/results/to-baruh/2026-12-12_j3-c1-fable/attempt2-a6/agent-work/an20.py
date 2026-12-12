import numpy as np, sys
sys.path.insert(0, "work")
from goomba_det import goomba_cols
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = sys.argv[1] if len(sys.argv) > 1 else "000"
t = np.load(f"log/calls/{call}/trace.npz"); zf = np.load(f"work/feats_{call}.npz")
f = zf["f"].reshape(-1, 64, 7, 7); valid = zf["valid"]; P = t["picture"]
gc = [goomba_cols(p) for p in P]
n = len(P)
for row in (6, 5):
    on = np.zeros((64, 7)); off = np.zeros((64, 7)); non = np.zeros(7); noff = np.zeros(7)
    fon = np.zeros((64, 7)); foff = np.zeros((64, 7))
    for c in range(3, 7):
        I = np.array([any(8*c+10 <= g <= 8*c+26 for g in gs) for gs in gc])
        N = np.array([not any(8*c-4 <= g <= 8*c+40 for g in gs) for gs in gc])
        A = f[:, :, row, c]
        on[:, c] = A[valid & I].mean(0); off[:, c] = A[valid & N].mean(0)
        fon[:, c] = (A[valid & I] > 0.1).mean(0); foff[:, c] = (A[valid & N] > 0.1).mean(0)
        non[c] = (valid & I).sum(); noff[c] = (valid & N).sum()
    print("row", row, "n on", non[3:], "n off", noff[3:])
    score = (fon - foff)[:, 3:7].mean(1)
    for ch in np.argsort(-score)[:10]:
        print(f"  ch{ch:2d}: on mean {on[ch,3:]} frac {fon[ch,3:]} | off mean {off[ch,3:]} frac {foff[ch,3:]}")
