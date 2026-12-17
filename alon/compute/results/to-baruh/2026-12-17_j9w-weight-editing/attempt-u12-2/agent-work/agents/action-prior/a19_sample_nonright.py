"""Render a random sample of normal-state (maxQ>40) non-rightward greedy decisions: each row = frames i-1, i, i+1, i+2.
python a19_sample_nonright.py SEED N OUT"""
import sys
import numpy as np
from common import *
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png

t = load_trace()
q, x, ep, st, act, rnd, pic = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"], t["picture"]
tr = np.load(ROOT / "work" / "agents" / "action-prior" / "mario_track.npz")
cam = tr["cam"]
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase = c["phase"]
cat = category(q.max(1))
M = margin(q)
seed, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
cand = np.flatnonzero(~rnd & (cat == 2) & (M > 0))
rng = np.random.default_rng(seed)
sel = np.sort(rng.choice(cand, n, replace=False))
SH = ["n", "R", "Ra", "Rb", "Rab", "a", "L", "La", "Lb", "Lab", "d", "u"]
imgs = []
for i in sel:
    for k in (-1, 0, 1, 2):
        j = min(max(i + k, 0), len(x) - 1)
        if ep[j] != ep[i]:
            j = i
        p = pic[j]
        rgb = np.stack([p, p, p], -1).copy()
        col = (x[j] - cam[j]) * 84 / 256
        c0, c1 = int(max(0, np.floor(col - 1))), int(min(84, np.ceil(col + 6.5)))
        rgb[82:84, c0:c1] = [255, 0, 0] if k == 0 else [0, 160, 255]
        imgs.append(rgb)
    seq = " ".join(f"{st[j]}:{x[j]}:{SH[act[j]]}{'*' if rnd[j] else ''}:{phase[j]}:{q[j].max():.0f}" for j in range(max(i - 2, 0), min(i + 4, len(x))) if ep[j] == ep[i])
    print(f"ep {ep[i]:2d} step {st[i]} x {x[i]} chose {NAMES[q[i].argmax()]} M={M[i]:.2f} | {seq}")
write_png(ROOT / "work" / "img" / out, tile(imgs, 8), scale=3)
