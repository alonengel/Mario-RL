"""Evaluate a hand-built detector unit on the recorded states.
A recipe: unit index, list of (feature index, weight), bias. The new pre-activation = old dead-row pre-activation
(kept, small random) + sum(w * feat) + (bias - old b7 is replaced by bias). Reports where it fires."""
import numpy as np
from common import load, ME

NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
_D = None


def data():
    global _D
    if _D is None:
        d = load()
        L = np.load(ME / "labels.npz")
        d["camv"] = d["cam"] - d["cam"][d["idx"][:, 0]]
        d["ndiff"] = L["ndiff"]
        d["pit_ahead"] = L["pit_ahead"]
        _D = d
    return _D


def activation(unit, terms, bias, keep_old=True):
    d = data()
    W7 = d["W7"].copy()
    b7 = d["b7"].copy()
    if not keep_old:
        W7[unit] = 0
    for f, w in terms:
        W7[unit, f] += w
    b7[unit] = bias
    pre = d["feat"].astype(np.float32) @ W7[unit] + b7[unit]
    return np.maximum(pre, 0), pre


def report(name, h, thr=0.5):
    d = data()
    x, ep, sx, pdist, camv = d["x_before"], d["episode"], d["sx"], d["pipe_dist"], d["camv"]
    q = d["q"]
    on = h > thr
    print(f"\n######## {name}: fires (h>{thr}) in {on.sum()} / {len(h)} states; mean h when on {h[on].mean() if on.any() else 0:.2f}, max {h.max():.2f}")
    print("  by x range: (n states, frac on, mean h)")
    for lo, hi in [(0, 250), (250, 330), (330, 430), (430, 450), (450, 560), (560, 595), (595, 640), (640, 700), (700, 723),
                   (723, 800), (800, 860), (860, 899), (899, 1000), (1000, 1100), (1100, 1300), (1300, 1400), (1400, 3200)]:
        m = (x >= lo) & (x < hi)
        if m.sum():
            print(f"    x {lo:4d}-{hi:4d}: n={m.sum():5d} on={on[m].mean():.2f} mean_h={h[m].mean():5.2f}")
    sit = {
        "pinned (sx<=6)": sx <= 6,
        "not pinned (sx>=20)": sx >= 20,
        "camera static (camv=0)": camv == 0,
        "scrolling (camv>=12)": camv >= 12,
        "pipe right (-4<=pd<=16)": (pdist >= -4) & (pdist <= 16),
        "pipe 17..60 ahead": (pdist > 16) & (pdist <= 60),
        "pipe far (pd>60)": pdist > 60,
        "pit ahead": d["pit_ahead"],
        "Q-collapsed (Qmax<5)": q.max(1) < 5,
        "normal (Qmax>40)": q.max(1) > 40,
    }
    print("  by situation:")
    for k, m in sit.items():
        if m.sum():
            print(f"    {k:28s} n={m.sum():5d} on={on[m].mean():.3f} mean_h={h[m].mean():5.2f}")
    return on
