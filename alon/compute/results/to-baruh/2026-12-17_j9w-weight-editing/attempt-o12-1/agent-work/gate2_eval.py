"""Analysis: two gated units (never-active units 0 and 1): g1 = ReLU(S - T1) with right-move bonuses c1,
g2 = ReLU(S - T2) with extra bonuses c2 (release). Prints release rates by Mario height at pipes and side effects."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left

U = [322, 349, 432, 379, 367]


def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)


def parse(s):
    d = dict()
    for item in s.split(","):
        k, v = item.split(":")
        d[int(k)] = float(v)
    return d


def make2(T1, c1, T2, c2, alpha=0.1):
    w = dict((k, v.copy()) for k, v in np.load("base.npz").items())
    for unit, T, c in ((0, T1, c1), (1, T2, c2)):
        w["7.weight"][unit] = (np.float32(alpha) * w["7.weight"][U].sum(0)).astype(np.float32)
        w["7.bias"][unit] = np.float32(alpha * (float(np.load("base.npz")["7.bias"][U].sum()) - T))
        w["9.weight"][:, unit] = 0
        for a, v in c.items():
            w["9.weight"][a, unit] = np.float32(v / alpha)
    return w


_cache = None


def pipe_states():
    global _cache
    if _cache is not None:
        return _cache
    out = []
    for call in ("000", "001", "002", "003"):
        t, r = load_trace(call)
        F = np.load(f"work/F_{call}.npy")
        ok = np.load(f"work/ok_{call}.npy")
        x = t["x_before"]
        sel = ok & (((x >= 718) & (x <= 723)) | ((x >= 893) & (x <= 899))) & (t["q"].max(1) < 30)
        for i in np.flatnonzero(sel):
            p = t["picture"][i]
            pl = pipe_left(p)
            if pl is None or pl < 10:
                continue
            mr = mario_low(p, pl - 7, pl - 2)
            if mr is None:
                continue
            g = "ground" if mr >= 68 else "64-68" if mr >= 64 else "56-64" if mr >= 56 else "<56"
            out.append((F[i], g, "p3" if x[i] < 800 else "p4"))
    _cache = (np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out]))
    return _cache


if __name__ == "__main__":
    T1, c1, T2, c2 = float(sys.argv[1]), parse(sys.argv[2]), float(sys.argv[3]), parse(sys.argv[4])
    w = make2(T1, c1, T2, c2)
    w0 = dict(np.load("base.npz"))
    HOLD = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
    RIGHT = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], bool)
    Fs, bands, pipes = pipe_states()
    Q, _ = head(w, Fs)
    rel = ~HOLD[Q.argmax(1)]
    right = RIGHT[Q.argmax(1)]
    parts = []
    for pp in ("p3", "p4"):
        for b in ("ground", "64-68", "56-64", "<56"):
            m = (bands == b) & (pipes == pp)
            parts.append(f"{pp} {b}: {rel[m].mean():.0%}")
    print(f"T1={T1} c1={c1} T2={T2} c2={c2}")
    print("   release " + " | ".join(parts) + f" | right-move share at pipes {right.mean():.0%}")
    changed, total = 0, 0
    for call in ("000", "001", "002", "003"):
        F = np.load(f"work/F_{call}.npy")
        ok = np.load(f"work/ok_{call}.npy")
        Q0, _ = head(w0, F)
        Q1, _ = head(w, F)
        hi = ok & (Q0.max(1) >= 15)
        changed += int((Q1[hi].argmax(1) != Q0[hi].argmax(1)).sum())
        total += int(hi.sum())
    print(f"   normal decisions changed vs base: {changed}/{total}")
