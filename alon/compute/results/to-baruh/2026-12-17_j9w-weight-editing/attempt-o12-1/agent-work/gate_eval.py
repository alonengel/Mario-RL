"""Analysis: a 'blocked' gate unit = ReLU(sum of the 5 blocked units' pre-activations - T), built in a never-active unit.
Prints release rates by Mario height at pipes, behaviour in the left-edge traps, and changed normal decisions vs base."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left

U = [322, 349, 432, 379, 367]
DEAD = 0


def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)


def make(T, coefs):
    w = dict((k, v.copy()) for k, v in np.load("base.npz").items())
    w["7.weight"][DEAD] = w["7.weight"][U].sum(0)
    w["7.bias"][DEAD] = w["7.bias"][U].sum() - np.float32(T)
    w["9.weight"][:, DEAD] = 0
    for a, c in coefs.items():
        w["9.weight"][a, DEAD] = np.float32(c)
    return w


if __name__ == "__main__":
    T = float(sys.argv[1])
    coefs = dict()
    for item in sys.argv[2].split(","):
        k, v = item.split(":")
        coefs[int(k)] = float(v)
    w = make(T, coefs)
    w0 = dict(np.load("base.npz"))
    HOLD = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
    RIGHT = np.array([0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], bool)
    cnt = dict()
    changed, total, lowq_right, lowq_n = 0, 0, 0, 0
    traps = dict()
    for call in ("000", "001", "002"):
        t, r = load_trace(call)
        F = np.load(f"work/F_{call}.npy")
        ok = np.load(f"work/ok_{call}.npy")
        Q, H = head(w, F)
        Q0, _ = head(w0, F)
        x = t["x_before"]
        hi = ok & (Q0.max(1) >= 15)
        changed += int((Q[hi].argmax(1) != Q0[hi].argmax(1)).sum())
        total += int(hi.sum())
        lo = ok & (Q0.max(1) < 5)
        lowq_right += int(RIGHT[Q[lo].argmax(1)].sum())
        lowq_n += int(lo.sum())
        for nm, (a_, b_) in (("edge612", (610, 614)), ("edge812", (810, 814))):
            m = ok & (x >= a_) & (x <= b_) & (Q0.max(1) < 6)
            c = np.bincount(Q[m].argmax(1), minlength=12)
            traps[nm] = traps.get(nm, np.zeros(12, int)) + c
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
            pp = "p3" if x[i] < 800 else "p4"
            key = (pp, g)
            rel = not HOLD[Q[i].argmax()]
            cnt[key] = (cnt.get(key, (0, 0))[0] + int(rel), cnt.get(key, (0, 0))[1] + 1)
    parts = []
    for pp in ("p3", "p4"):
        for g in ("ground", "64-68", "56-64"):
            a_, n_ = cnt.get((pp, g), (0, 0))
            parts.append(f"{pp} {g}: {a_ / max(1, n_):.0%}")
    print(f"T={T} coefs={coefs} | release " + " | ".join(parts))
    print(f"   low-Q (<5) states choosing a right move: {lowq_right}/{lowq_n}; normal decisions changed vs base: {changed}/{total}")
    print("   traps:", dict((k, " ".join(f"{NAMES[i]}={v[i]}" for i in range(12) if v[i])) for k, v in traps.items()))
