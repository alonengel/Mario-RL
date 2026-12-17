"""Scroll sensitivity on REAL backgrounds: for many recorded frames, build a static stack (4 copies) and
scrolled stacks (older frames shifted right by s px per step => camera moving right), compare live features."""
import numpy as np
from probe_lib import feats, _pic
from common import ME

np.set_printoptions(precision=2, suppress=True, linewidth=220)
rng = np.random.default_rng(0)
N = len(_pic)
sel = rng.choice(N, 400, replace=False)
live = np.load(ME / "live_features.npy")


def scrolled(img, s):
    # newest frame = img; frame k steps older shows the scene shifted RIGHT by k*s px (camera was further left)
    out = []
    for k in (3, 2, 1, 0):
        sh = k * s
        f = img.copy()
        if sh > 0:
            f[12:, sh:] = img[12:, :-sh]
            f[12:, :sh] = img[12:, :1]  # pad with the edge column (unknown scene)
        out.append(f)
    return np.stack(out)


res = {}
for s in (0, 1, 2, 3):
    stacks = np.stack([scrolled(_pic[i].astype(np.float32), s) for i in sel])
    F = feats(stacks).reshape(len(sel), -1)
    res[s] = F
np.savez(ME / "scroll_probe.npz", sel=sel, **{f"s{s}": res[s] for s in res})
print("features most changed by scrolling (mean over 400 real frames), rows 0..6:")
for s in (1, 2, 3):
    D = res[s] - res[0]
    md = D.mean(0)
    sd = D.std(0)
    cons = np.where(md > 0, (D > 0).mean(0), (D < 0).mean(0))
    score = md / (sd + 0.2)
    o = np.argsort(-np.abs(score))[:20]
    print(f"\n s={s} px/step:")
    for f in o:
        c, r, col = f // 49, (f % 49) // 7, f % 7
        print(f"   f{f:4d} ch{c:2d} r{r} c{col}: static mean {res[0][:, f].mean():5.2f}  change {md[f]:+5.2f}±{sd[f]:4.2f}  same-sign frac {cons[f]:.2f}")
# aggregate per channel and row: mean change summed over columns
print("\nper channel x row: mean change (s=3) summed over the 7 columns")
D = (res[3] - res[0]).reshape(-1, 64, 7, 7).mean(0).sum(2)
for c in [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]:
    print(f"  ch{c:2d}: " + " ".join(f"{v:+5.2f}" for v in D[c]))
