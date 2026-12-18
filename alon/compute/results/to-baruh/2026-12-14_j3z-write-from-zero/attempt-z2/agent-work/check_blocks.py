"""Made-up maps with random blocks in rows 3 and 7 around a Mario on the ground or one row up, to exercise the
landmark pre-hop and the low-ceiling rule of a design.  usage: check_blocks.py design5 work/try5.npz"""
import importlib, sys
import numpy as np, torch
sys.path.insert(0, "work"); sys.path.insert(0, ".")
from mario_tool import forward
design = importlib.import_module(sys.argv[1]); path = sys.argv[2]
w = dict(np.load(path)); units = np.load(path.replace(".npz", "_units.npy"), allow_pickle=True)
labels = np.array([u[0] for u in units]); names = sorted(set(labels))
rng = np.random.default_rng(11)
N = 40000
out = np.zeros((N, 4, 13, 16), np.uint8)
for i in range(N):
    g = np.zeros((13, 16), np.uint8); g[11:, :] = 1
    c = int(rng.integers(3, 12))
    for row, p in ((7, 0.45), (3, 0.6)):
        for x in range(max(0, c - 1), min(16, c + 8)):
            if rng.random() < p: g[row, x] = 1
    rising = rng.random() < 0.5
    rows = [9, 10, 10, 10] if rising else [10, 10, 10, 10]
    if rng.random() < 0.15: rows[2] = 9
    ens = [c + int(d) for d in rng.choice(np.arange(0, 8), size=int(rng.integers(0, 3)), replace=False)]
    for f in range(4):
        m = g.copy()
        for ex in ens:
            if 0 <= ex + f < 16 and m[10, ex + f] == 0: m[10, ex + f] = 2
        cc = c if f == 0 else int(np.clip(c + rng.integers(-1, 2), 0, 15))
        m[rows[f], cc] = 3
        out[i, 3 - f] = m
with torch.no_grad():
    q, h = forward({k: torch.from_numpy(v) for k, v in w.items()}, torch.from_numpy(out))
a = (q[:, 1] > q[:, 0]).numpy(); h = h.numpy()[:, :len(units)]
refs = [design.ref(s) for s in out]
tot = 0
for nm in names:
    want = np.array([r[nm] for r in refs]); got = (h[:, labels == nm] > 0).any(axis=1)
    tot += int((want != got).sum())
    if want.sum() or got.sum():
        print(f"  rule {nm:9s}: fires {int(want.sum()):6d}  disagree {int((want != got).sum())}")
want_a = np.array([design.action(r) for r in refs])
tot += int((want_a != a).sum())
print(f"  ACTION: A in {int(want_a.sum())} of {N}, disagree {int((want_a != a).sum())}   TOTAL {tot}")
