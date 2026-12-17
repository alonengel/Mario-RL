"""Checks for the report: (a) full tally of call-000 non-twin argmax changes under try1 + unit 3, by (old -> new, phase);
(b) call-001 changed rows that also exist identically in call 000 (same episode, step, x and recorded Q): their call-000
phase label; (c) close-up crops (cols 28..55, x5) of the call-001 twin flips without a call-000 label -> spot001_new.png."""
import sys

import numpy as np

from auclib import HAS_A, NAMES, OUT, ROOT, TWIN, load0, load_trace, load_weights
from font import draw_text

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import stack_index  # noqa: E402
from png import save_png, upscale  # noqa: E402

d, t0 = load0()
z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
w1 = load_weights(ROOT / "work/try1.npz")
h3 = np.maximum(np.load(OUT / "det_act_000.npz")["z"], 0)
col = np.load(OUT / "det_w9col.npy").astype(np.float64)
q_old = z["h"].astype(np.float64) @ w1["9.weight"].T.astype(np.float64) + w1["9.bias"]
q_new = q_old + h3[:, None] * col[None]
a0, a1 = q_old.argmax(1), q_new.argmax(1)
twin = np.array([TWIN.get(int(a), -1) for a in a0])
other = (a0 != a1) & ~(HAS_A[a0] & (a1 == twin))
tally = {}
for j in np.flatnonzero(other):
    k = f"{NAMES[a0[j]]}->{NAMES[a1[j]]} [{'GUDA?'[d['phase'][j]]}]"
    tally[k] = tally.get(k, 0) + 1
print("(a) call 000 non-twin changes:", other.sum(), dict(sorted(tally.items(), key=lambda kv: -kv[1])))

t1, _ = load_trace(1)
fz = np.load(OUT / "flips_001.npz")
rows1 = fz["rows"]
ch1 = fz["flip"] | fz["other"]
key0 = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(d["ep"], d["step"]))}
same, lab = [], {}
for j in np.flatnonzero(ch1):
    r = rows1[j]
    k = (int(t1["episode"][r]), int(t1["step"][r]))
    if k in key0:
        i = key0[k]
        if d["x"][i] == t1["x_before"][r] and np.abs(d["q"][i] - t1["q"][r]).max() < 1e-3:
            same.append(j)
            lab["GUDA?"[d["phase"][i]]] = lab.get("GUDA?"[d["phase"][i]], 0) + 1
print(f"(b) call-001 changed rows identical to a call-000 row: {len(same)} of {ch1.sum()}; call-000 labels {lab}")
x1 = t1["x_before"][rows1]
near_pipe = np.min(np.abs(x1[:, None] - np.array([594, 722, 898])[None]), axis=1) <= 6
new_flips = [j for j in np.flatnonzero(fz["flip"] & ~near_pipe) if j not in set(same)]
print("    twin flips away from pipe bases without a call-000 twin row:",
      [(int(t1['episode'][rows1[j]]), int(t1['step'][rows1[j]]), int(x1[j])) for j in new_flips])
idx, _v, _p = stack_index(t1)
K = 5
tiles = []
for j in new_flips:
    r = rows1[j]
    fr = [upscale(t1["picture"][idx[r, k]][12:84, 28:56], K) for k in range(4)]
    sep = np.full((72 * K, 4), 255, np.uint8)
    strip = np.concatenate([fr[0], sep, fr[1], sep, fr[2], sep, fr[3]], axis=1)
    img = np.zeros((strip.shape[0] + 14, strip.shape[1], 3), np.uint8)
    img[14:] = strip[..., None]
    for k in range(4):
        x0 = k * (28 * K + 4)
        for rr in range(16, 84, 8):
            img[14 + (rr - 12) * K, x0:x0 + 6] = (255, 0, 0)
    draw_text(img, f"E{t1['episode'][r]} S{t1['step'][r]} X{x1[j]} {NAMES[fz['a_old'][j]]}>{NAMES[fz['a_new'][j]]}", 1, 2,
              (255, 255, 0), k=2)
    tiles.append(img)
H, W = tiles[0].shape[:2]
cols = 2
nr = (len(tiles) + cols - 1) // cols
canvas = np.full((nr * (H + 6), cols * (W + 10), 3), 40, np.uint8)
for i, ti in enumerate(tiles):
    rr, cc = divmod(i, cols)
    canvas[rr * (H + 6): rr * (H + 6) + H, cc * (W + 10): cc * (W + 10) + W] = ti
save_png(OUT / "spot001_new.png", canvas)
print("saved spot001_new.png", len(tiles))
