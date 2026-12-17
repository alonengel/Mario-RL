"""Phase labels (0 GROUND, 1 UP, 2 DOWN, 3 APEX, 4 UNSURE) for calls 000 and 001: a copy of the rules of
work/analysis/jump-phase/labels.py applied to loc_000.npz / loc_001.npz (support map from call 000 only, so call-000
labels are identical to the round-1 labels). Writes lab_000.npz, lab_001.npz."""
import numpy as np

from p3c import HERE, ROOT, load_trace


def support_map(f, ep, x):
    n = len(f)
    pts = {}
    k = 0
    while k < n:
        j = k
        while j + 1 < n and ep[j + 1] == ep[k] and np.abs(f[k:j + 2] - np.median(f[k:j + 2])).max() <= 1:
            j += 1
        if j - k + 1 >= 4:
            L = int(round(np.median(f[k:j + 1])))
            if L <= 66:
                pts.setdefault(L, []).extend(x[k:j].tolist())
        k = j + 1
    sup = []
    for L, xs in pts.items():
        xs = np.unique(xs)
        a = xs[0]
        for p, q in zip(xs[:-1], xs[1:]):
            if q - p > 12:
                sup.append((L, a - 2, p + 2))
                a = q
        sup.append((L, a - 2, xs[-1] + 2))
    return sup


def label(f, top, conf, ep, x, sup):
    c = (f + top) / 2.0
    n = len(f)
    phase = np.full(n, 4, int)
    first = np.r_[True, ep[1:] != ep[:-1]]
    for k in range(n):
        if first[k]:
            continue
        levels = {72} | {L for L, lo, hi in sup if lo <= x[k] <= hi}
        d1 = c[k] - c[k - 1]
        k2 = k - 2 if k >= 2 and ep[k - 2] == ep[k] else k - 1
        d2 = c[k] - c[k2]
        if abs(f[k] - f[k - 1]) > 10 or (conf[k] < 1.5 and f[k] < 82):
            phase[k] = 4
            continue
        df, dt = f[k] - f[k - 1], top[k] - top[k - 1]
        g = any((L - 1 <= f[k] <= L + 1 and df >= -1) or
                (L - 3 <= f[k] <= L + 1 and abs(df) <= 2 and abs(dt) <= 1) or
                (L - 3 <= f[k] <= L - 2 and L - 7 <= top[k] <= L - 4 and df >= 0 and dt >= 0) for L in levels)
        if g:
            phase[k] = 0
        elif f[k] >= 82:
            phase[k] = 2
        elif d1 <= -0.75 or (abs(d1) < 0.75 and d2 <= -1.0):
            phase[k] = 1
        elif d1 >= 0.75 or (abs(d1) < 0.75 and d2 >= 1.0):
            phase[k] = 2
        else:
            phase[k] = 0 if any(L - 3 <= f[k] <= L + 1 for L in levels) else 3
    return phase


def main():
    t0, _ = load_trace(0)
    L0 = np.load(HERE / "loc_000.npz")
    f0 = L0["y"].astype(int)
    sup = support_map(f0, t0["episode"], t0["x_before"].astype(int))
    for call in (0, 1):
        t, _ = load_trace(call)
        L = np.load(HERE / f"loc_{call:03d}.npz")
        f = L["y"].astype(int)
        ph = label(f, L["top"].astype(float), L["conf"], t["episode"], t["x_before"].astype(int), sup)
        np.savez(HERE / f"lab_{call:03d}.npz", phase=ph, f=f)
        print("call", call, "phase counts", np.bincount(ph, minlength=5))
    ref = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
    mine = np.load(HERE / "lab_000.npz")["phase"]
    print("call-000 labels identical to round 1:", (ref == mine).mean())
    print("support levels (L: x range):", sorted(sup))


if __name__ == "__main__":
    main()
