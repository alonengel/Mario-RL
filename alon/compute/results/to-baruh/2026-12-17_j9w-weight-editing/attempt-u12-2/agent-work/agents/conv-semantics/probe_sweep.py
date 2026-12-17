"""Sweep sprites across columns on the clean background; report per-channel responses (diff vs background)."""
import numpy as np
from probe_lib import make_bg, paste, pit, feats, static
from common import ME

np.set_printoptions(precision=1, suppress=True, linewidth=220)
ACT = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
bg = make_bg()
F0 = feats(static(bg)[None])[0]
print("background feature maps (active channels):")
for c in ACT:
    print(f" ch{c:2d} rows:", " | ".join(" ".join(f"{v:3.1f}" for v in F0[c, r]) for r in range(7)))

cols = list(range(0, 80, 4))
exps = {
    "mario_ground": [static(paste(bg, "mario_jump", 66, c)) for c in cols],
    "mario_air(r45)": [static(paste(bg, "mario_jump", 45, c)) for c in cols],
    "goomba": [static(paste(bg, "goomba", 67, c)) for c in cols],
    "pipe4": [static(paste(bg, "pipe4", 50, c)) for c in cols],
    "pit10": [static(pit(bg, c)) for c in cols],
}
res = {}
for name, stacks in exps.items():
    Fx = feats(np.stack(stacks))
    D = Fx - F0[None]
    res[name] = D
    print(f"\n===== {name}: per channel, for sprite col c: max positive diff @(row,col) ; most negative diff")
    for ch in ACT:
        parts = []
        for k, c in enumerate(cols):
            m = D[k, ch]
            i = np.unravel_index(np.argmax(m), m.shape)
            parts.append(f"{c:2d}:{m[i]:4.1f}@{i[0]}{i[1]}")
        mx = max(D[:, ch].max(), 0)
        mn = D[:, ch].min()
        if mx > 0.5 or mn < -0.5:
            print(f" ch{ch:2d} (max {mx:4.1f} min {mn:5.1f}) " + " ".join(parts))
np.savez(ME / "probe_sweep.npz", F0=F0, cols=np.array(cols), **res)
