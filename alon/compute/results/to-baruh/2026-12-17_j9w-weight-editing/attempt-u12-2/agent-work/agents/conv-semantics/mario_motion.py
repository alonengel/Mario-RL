"""Natural experiment for Mario's own motion: same scene (cam ~614), Mario at the left edge,
fully static stacks vs stacks where something moves (Mario jumping in place)."""
import numpy as np
from common import load, ME

np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = load()
F = d["feat"].astype(np.float32)
cam, sx, idx = d["cam"], d["sx"], d["idx"]
L = np.load(ME / "labels.npz")
ndiff, mdiff = L["ndiff"], L["mdiff"]
camv = cam - cam[idx[:, 0]]
live = np.load(ME / "live_features.npy")
ex = d["exact"]
for c0 in (614, 814):
    scene = ex & (np.abs(cam - c0) < 3) & (camv == 0) & (sx <= 6)
    st = scene & (ndiff <= 5)
    mv = scene & (ndiff > 20)
    print(f"\n=== scene cam~{c0}, Mario at left edge: static n={st.sum()}  moving n={mv.sum()}")
    if st.sum() < 20 or mv.sum() < 20:
        continue
    a, b = F[st][:, live], F[mv][:, live]
    ma, mb, sa, sb = a.mean(0), b.mean(0), a.std(0), b.std(0)
    score = (ma - mb) / np.sqrt(0.5 * (sa ** 2 + sb ** 2) + 1e-3)
    o = np.argsort(-np.abs(score))[:15]
    for k in o:
        f = live[k]
        c, r, col = f // 49, (f % 49) // 7, f % 7
        print(f"   f{f:4d} ch{c:2d} r{r} c{col}: static {ma[k]:5.2f}±{sa[k]:4.2f} moving {mb[k]:5.2f}±{sb[k]:4.2f} d'={score[k]:+5.2f}")
    # total feature-space distance
    print("   mean |static - moving| over live features: %.3f ; max %.3f" % (np.abs(ma - mb).mean(), np.abs(ma - mb).max()))
