"""Offline check of an edit on recorded states (call 000).
hidden = relu(feat @ W7.T + b7), Q = hidden @ W9.T + b9 (float32), compared with base weights."""
import numpy as np
from common import load, NAMES, ROOT

_D = None


def data():
    global _D
    if _D is None:
        d = load(with_feat=True)
        w = d["w"]
        F = d["feat"].astype(np.float32)
        Hb = np.maximum(F @ w["7.weight"].T + w["7.bias"], 0)
        Qb = Hb @ w["9.weight"].T + w["9.bias"]
        d["F"] = F
        d["Hb"] = Hb
        d["Qb"] = Qb
        _D = d
    return _D


def evaluate(wn, label="", verbose=True, recompute_hidden=None):
    d = data()
    w = d["w"]
    F, Qb, Hb = d["F"], d["Qb"], d["Hb"]
    x, ep, step = d["x"], d["ep"], d["step"]
    if recompute_hidden is None:
        recompute_hidden = not (np.array_equal(wn["7.weight"], w["7.weight"]) and np.array_equal(wn["7.bias"], w["7.bias"]))
    Hn = np.maximum(F @ wn["7.weight"].T + wn["7.bias"], 0) if recompute_hidden else Hb
    Qn = Hn @ wn["9.weight"].T + wn["9.bias"]
    mq = Qb.max(1)
    gb, gn = Qb.argmax(1), Qn.argmax(1)
    cls = np.where(mq < 5, 0, np.where(mq <= 40, 1, 2))
    out = {"Qn": Qn, "gb": gb, "gn": gn, "cls": cls}
    if verbose:
        print(f"\n######## {label}")
        for c, nm in enumerate(["stuck(<5)", "inter(5-40)", "normal(>40)"]):
            m = cls == c
            ch = m & (gb != gn)
            right = np.isin(gn[m], [2, 4])
            print(f"  {nm:12s} n={m.sum():5d} changed={ch.sum():5d} ({ch.sum()/max(m.sum(),1):.3f})  "
                  f"new greedy R+A={np.mean(gn[m]==2):.3f} R+A+B={np.mean(gn[m]==4):.3f} (R+A or R+A+B {right.mean():.3f})")
            if c > 0 and ch.sum():
                pairs = {}
                for i in np.flatnonzero(ch):
                    k = f"{NAMES[gb[i]]}->{NAMES[gn[i]]}"
                    pairs[k] = pairs.get(k, 0) + 1
                print("     changes:", dict(sorted(pairs.items(), key=lambda kv: -kv[1])))
                xs = x[ch]
                h, b = np.histogram(xs, bins=[0, 300, 400, 480, 560, 600, 640, 700, 726, 800, 888, 900, 1200, 3300])
                print("     by x:", " ".join(f"{b0}-{b1}:{n}" for b0, b1, n in zip(b[:-1], b[1:], h) if n))
        # stuck states not made rightward: where
        m = (cls == 0) & ~np.isin(gn, [2, 4])
        if m.sum():
            h, b = np.histogram(x[m], bins=[0, 400, 480, 561, 601, 641, 712, 726, 760, 831, 888, 901, 3300])
            print("  stuck states NOT rightward(R+A/R+A+B):", m.sum(), " by x:", " ".join(f"{b0}-{b1}:{n}" for b0, b1, n in zip(b[:-1], b[1:], h) if n))
            cnt = np.bincount(gn[m], minlength=12)
            print("     their new greedy:", {NAMES[a]: int(cnt[a]) for a in np.argsort(-cnt) if cnt[a]})
    return out


def list_changes(out, cls_sel=(1, 2), maxn=60):
    d = data()
    x, ep, step = d["x"], d["ep"], d["step"]
    Qb = d["Qb"]
    Qn = out["Qn"]
    gb, gn, cls = out["gb"], out["gn"], out["cls"]
    idx = np.flatnonzero(np.isin(cls, cls_sel) & (gb != gn))
    for i in idx[:maxn]:
        print(f"   ep {ep[i]:2d} step {step[i]:4d} x {x[i]:4d} maxQ {Qb[i].max():6.1f}  {NAMES[gb[i]]:6s}->{NAMES[gn[i]]:6s}  "
              f"base gap {Qb[i, gb[i]] - Qb[i, gn[i]]:.2f}  new gap {Qn[i, gn[i]] - Qn[i, gb[i]]:.2f}")
