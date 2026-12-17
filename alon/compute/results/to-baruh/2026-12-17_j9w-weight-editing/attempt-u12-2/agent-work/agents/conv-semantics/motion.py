"""Is the conv stack sensitive to motion (differences between the 4 frames)?
1) layer-0 filters: per-frame weight sums / norms and cross-frame similarity.
2) probes: static scene vs scene where Mario moves / background scrolls between frames."""
import numpy as np
from probe_lib import make_bg, paste, feats, _w
from common import ME

np.set_printoptions(precision=2, suppress=True, linewidth=220)
W0 = _w["0.weight"]  # (32,4,8,8)
print("layer0: per-frame weight sum | per-frame L2 | cos(frame3, frame0)")
for k in range(32):
    s = W0[k].sum((1, 2))
    n = np.linalg.norm(W0[k].reshape(4, -1), axis=1)
    a, b = W0[k, 3].ravel(), W0[k, 0].ravel()
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    print(f"  f{k:2d} sums {s} norms {n} cos30 {cos:+.2f}")

ACT = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
bg = make_bg()
c = 37
# Mario static vs moving right 2 px/decision-frame (oldest first), on the ground
st = np.stack([paste(bg, "mario_jump", 66, c)] * 4)
mv = np.stack([paste(bg, "mario_jump", 66, c - 6 + 2 * k) for k in range(4)])
mvL = np.stack([paste(bg, "mario_jump", 66, c + 6 - 2 * k) for k in range(4)])
up = np.stack([paste(bg, "mario_jump", 60 - 3 * k, c) for k in range(4)])  # rising jump
# background scroll: shift whole picture rows 12.. left by k px per frame (camera moving right)
big = np.concatenate([bg, bg[:, :40]], 1)
scr = np.stack([np.concatenate([bg[:12], big[12:, 3 * (3 - k):3 * (3 - k) + 84]], 0) for k in range(4)])
Fs = feats(np.stack([st, mv, mvL, up, scr, np.stack([bg] * 4)]))
names = ["static", "moveR", "moveL", "rise", "scroll", "bg"]
for ch in ACT:
    print(f"ch{ch:2d}: " + " | ".join(f"{n}: sum {Fs[i, ch].sum():6.2f}" for i, n in enumerate(names)))
print("\nmax |moveR - static| per channel and where:")
for ch in ACT:
    dd = Fs[1, ch] - Fs[0, ch]
    i = np.unravel_index(np.argmax(np.abs(dd)), dd.shape)
    d2 = Fs[4, ch] - Fs[5, ch]
    j = np.unravel_index(np.argmax(np.abs(d2)), d2.shape)
    print(f"  ch{ch:2d} moveR-static {dd[i]:+5.2f}@{i}   scroll-bg {d2[j]:+5.2f}@{j}")
