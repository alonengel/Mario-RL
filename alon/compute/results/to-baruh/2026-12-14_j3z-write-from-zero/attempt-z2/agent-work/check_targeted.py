"""Extra made-up maps that exercise the enemy-hold / let-go / pit rules of a design: Mario rising from the ground
with enemies placed at chosen columns ahead, optional pipe, optional pit.  usage: check_targeted.py design2 work/try2.npz"""
import importlib, sys
import numpy as np, torch
sys.path.insert(0, "work"); sys.path.insert(0, ".")
from mario_tool import forward
design = importlib.import_module(sys.argv[1]); path = sys.argv[2]
w = dict(np.load(path)); units = np.load(path.replace(".npz", "_units.npy"), allow_pickle=True)
labels = np.array([u[0] for u in units]); names = sorted(set(labels))
rng = np.random.default_rng(7)
N = 40000
out = np.zeros((N, 4, 13, 16), np.uint8)
for i in range(N):
    g = np.zeros((13, 16), np.uint8); g[11:, :] = 1
    c = int(rng.integers(3, 13))
    floor = 10
    if rng.random() < 0.25:                                   # a pipe / wall somewhere ahead
        x = c + int(rng.integers(1, 7)); h = int(rng.integers(1, 5))
        if x < 16: g[11 - h:11, x:x + 2] = 1
    if rng.random() < 0.25:                                   # a pit somewhere ahead
        x = c + int(rng.integers(0, 6))
        if x < 16: g[11:, x:x + int(rng.integers(2, 4))] = 0
    if rng.random() < 0.2:                                    # Mario stands/rises on a raised floor (stairs)
        h = int(rng.integers(1, 5)); g[11 - h:11, max(0, c - 1):c + 1] = 1; floor = 10 - h
    k = int(rng.integers(0, 6))                               # rows risen so far
    rows = [floor - k]
    for _ in range(3):
        rows.append(min(floor, rows[-1] + int(rng.integers(0, 2))))
    rows = [max(0, r) for r in rows]
    ens = [c + int(d) for d in rng.choice(np.arange(-1, 9), size=int(rng.integers(0, 4)), replace=False)]
    for f in range(4):
        m = g.copy()
        for ex in ens:
            exx = ex + (f if rng.random() < 0.5 else 0)       # enemies drift between frames (older = further right)
            if 0 <= exx < 16 and m[10, exx] == 0: m[10, exx] = 2
        cc = int(np.clip(c + rng.integers(-1, 2), 0, 15)) if f else c
        if m[rows[f], cc] != 1: m[rows[f], cc] = 3
        elif f == 0: m[rows[f], cc] = 3
        out[i, 3 - f] = m
with torch.no_grad():
    q, h = forward({k: torch.from_numpy(v) for k, v in w.items()}, torch.from_numpy(out))
a = (q[:, 1] > q[:, 0]).numpy(); h = h.numpy()[:, :len(units)]
refs = [design.ref(s) for s in out]
tot = 0
for nm in names:
    want = np.array([r[nm] for r in refs]); got = (h[:, labels == nm] > 0).any(axis=1)
    tot += int((want != got).sum())
    print(f"  rule {nm:9s}: fires {int(want.sum()):6d}  disagree {int((want != got).sum())}")
want_a = np.array([design.action(r) for r in refs])
tot += int((want_a != a).sum())
print(f"  ACTION: A in {int(want_a.sum())} of {N}, disagree {int((want_a != a).sum())}   TOTAL {tot}")
