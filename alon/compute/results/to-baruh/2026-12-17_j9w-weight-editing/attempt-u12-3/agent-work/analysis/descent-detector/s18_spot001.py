"""Visual spot-check of call-001 rows changed by the detector column: 4-picture input stacks (oldest -> newest) with
labels. Groups: (A) A->twin flips away from pipe bases, (B) changes at pipe bases (x within 6 px of 594 / 722 / 898
and Qmax <= 20), (C) 'up' -> other. -> spot001.png; prints the list."""
import sys

import numpy as np

from auclib import NAMES, OUT, ROOT, load_trace
from font import draw_text

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import stack_index  # noqa: E402
from png import save_png, upscale  # noqa: E402

t1, _ = load_trace(1)
z = np.load(OUT / "flips_001.npz")
rows, h3, a_old, a_new, flip, other = z["rows"], z["h3"], z["a_old"], z["a_new"], z["flip"], z["other"]
idx, _v, _p = stack_index(t1)
x = t1["x_before"][rows]
qmax = t1["q"][rows].max(1)
near_pipe = (np.min(np.abs(x[:, None] - np.array([594, 722, 898])[None]), axis=1) <= 6) & (qmax <= 20)
changed = flip | other
A = np.flatnonzero(flip & ~near_pipe)
B = np.flatnonzero(changed & near_pipe)
C = np.flatnonzero(other & (a_old == 11))
print(f"changed {changed.sum()}: A->twin away from pipe bases {len(A)}, at pipe bases {len(B)} "
      f"(of which ->L {int((a_new[B] == 6).sum())}), up->other {len(C)}")
rng = np.random.default_rng(2)
pickB = rng.choice(B, min(4, len(B)), replace=False)
sel = [("A", j) for j in A[:14]] + [("B", j) for j in sorted(pickB)] + [("C", j) for j in C[:6]]
K = 2
tiles = []
for g, j in sel:
    r = rows[j]
    fr = [upscale(t1["picture"][idx[r, k]], K) for k in range(4)]
    sep = np.full((84 * K, 3), 255, np.uint8)
    strip = np.concatenate([fr[0], sep, fr[1], sep, fr[2], sep, fr[3]], axis=1)
    img = np.zeros((strip.shape[0] + 14, strip.shape[1], 3), np.uint8)
    img[14:] = strip[..., None]
    lab = f"{g} E{t1['episode'][r]} S{t1['step'][r]} X{x[j]} {NAMES[a_old[j]]}>{NAMES[a_new[j]]} H{h3[j]:.1f} Q{qmax[j]:.0f}"
    draw_text(img, lab, 1, 2, (255, 255, 0) if g == "A" else ((255, 120, 120) if g == "B" else (0, 255, 255)), k=2)
    tiles.append(img)
    print(lab)
H, W = tiles[0].shape[:2]
cols = 2
nr = (len(tiles) + cols - 1) // cols
canvas = np.full((nr * (H + 6), cols * (W + 10), 3), 40, np.uint8)
for i, ti in enumerate(tiles):
    rr, cc = divmod(i, cols)
    canvas[rr * (H + 6): rr * (H + 6) + H, cc * (W + 10): cc * (W + 10) + W] = ti
save_png(OUT / "spot001.png", canvas)
