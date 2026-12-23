"""Place table: the code that the compression model gives at each camera position s (analysis + template lookup)."""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *


def samples(calls, exclude=None):
    """all recorded decisions of the given calls: (call, episode, s, code)"""
    C, E, S, X = [], [], [], []
    for c in calls:
        t = load_trace(c)
        s = np.load(f"work/s{c:03d}.npy")
        loc = np.load(f"work/loc{c:03d}.npy")
        ok = np.ones(len(s), bool)
        if exclude is not None:
            ok &= ~exclude(c, t)
        C.append(np.full(ok.sum(), c)); E.append(t["episode"][ok]); S.append(s[ok]); X.append(t["hidden"][ok, :32].astype(np.float64))
    return np.concatenate(C), np.concatenate(E), np.concatenate(S), np.concatenate(X)


def template_at(sc, call, ep, s, code, half=5.0, skip=None):
    """mean code of the decisions recorded within `half` px of camera position sc: first averaged inside each game,
    then over games (so a game that stood still there does not dominate). Returns (template, number of games)."""
    while True:
        m = np.abs(s - sc) <= half
        if skip is not None:
            m &= ~skip
        if m.any():
            break
        half += 3.0
        if half > 20:
            return None, 0
    keys = call[m] * 1000 + ep[m]
    means = [code[m][keys == k].mean(0) for k in np.unique(keys)]
    return np.mean(means, 0), len(means)


if __name__ == "__main__":
    np.set_printoptions(linewidth=250, suppress=True, precision=2)
    call, ep, s, code = samples([0])
    print("samples", len(s), "max s", s.max())
    # hold one game out: distance from each of its decisions to the nearest template made from the other games
    grid = np.arange(0, 1272, 12.0)
    for e in (2, 12, 15, 22, 29, 20):
        skip = ep == e
        T, ok = [], []
        for sc in grid:
            tpl, n = template_at(sc, call, ep, s, code, skip=skip)
            if tpl is not None:
                T.append(tpl); ok.append(sc)
        T = np.array(T); ok = np.array(ok)
        me = np.flatnonzero(skip & (s <= ok.max() + 6))
        d = np.linalg.norm(code[me][:, None] - T[None], axis=2)
        near = d.min(1); where = ok[d.argmin(1)]
        err = where - s[me]
        print(f"held-out game {e}: n {len(me)} | dist to nearest template p50 {np.percentile(near,50):.2f} p90 {np.percentile(near,90):.2f} p99 {np.percentile(near,99):.2f} max {near.max():.2f}"
              f" | position error of nearest template: p50 |e| {np.percentile(np.abs(err),50):.1f} p90 {np.percentile(np.abs(err),90):.1f} p99 {np.percentile(np.abs(err),99):.1f} max {np.abs(err).max():.1f}")
