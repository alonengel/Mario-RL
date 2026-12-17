"""Decompose the pre-activation of selected hidden units into channel/position contributions,
comparing state groups. python unit_decomp.py UNIT [UNIT ...]"""
import sys
import numpy as np
from common import load, ME

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = load()
W7, b7 = d["W7"], d["b7"]
feat = d["feat"]
q = d["q"]
sx = d["sx"]
H = d["hidden"].astype(np.float32)
groups = {
    "stuck": q.max(1) < 5,
    "normal": q.max(1) > 40,
}
ACT = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
means = {k: feat[m].astype(np.float32).mean(0) for k, m in groups.items()}
for h in [int(a) for a in sys.argv[1:]]:
    w = W7[h].reshape(64, 7, 7)
    print(f"\n######## unit {h}: bias {b7[h]:+.3f}, |w| row norm {np.linalg.norm(W7[h]):.3f}, norm on live chans {np.linalg.norm(w[ACT]):.3f}")
    for k, m in groups.items():
        pre = feat[m].astype(np.float32) @ W7[h] + b7[h]
        print(f"  {k}: pre-act mean {pre.mean():+.2f} std {pre.std():.2f} frac>0 {(pre > 0).mean():.2f}")
    cs = w * means["stuck"].reshape(64, 7, 7)
    cn = w * means["normal"].reshape(64, 7, 7)
    print("  per-channel contribution (stuck, normal, diff):")
    for c in ACT:
        print(f"    ch{c:2d} {cs[c].sum():+7.2f} {cn[c].sum():+7.2f} {cs[c].sum() - cn[c].sum():+7.2f}")
    diff = (cs - cn).reshape(-1)
    o = np.argsort(-np.abs(diff))[:12]
    print("  top feature contribution differences (stuck - normal): feature (c,r,col) w, mean_stuck, mean_normal, diff")
    for f in o:
        c, r, col = f // 49, (f % 49) // 7, f % 7
        print(f"    f{f:4d} (ch{c:2d},r{r},c{col}) w={W7[h, f]:+.3f} ms={means['stuck'][f]:5.2f} mn={means['normal'][f]:5.2f} diff={diff[f]:+6.2f}")
