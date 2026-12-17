"""Analysis only: release rates by Mario height at pipes for hand-picked bonus settings (R, RA, RB, RAB per blocked unit)."""
import numpy as np, sys
sys.path.insert(0, "work")
from common import *
from mario_row import pipe_left


def mario_low(p, c0, c1):
    p = p.astype(int)
    band = p[14:71, c0:c1]
    rows = np.flatnonzero((np.abs(band - 137) > 8).any(1))
    return None if len(rows) == 0 else int(rows.max() + 14)


U = [322, 349, 432, 379, 367]
w0 = dict(np.load("base.npz"))
states = []
for call in ("000", "001", "002"):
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
        band = "ground" if mr >= 68 else "64-68" if mr >= 64 else "56-64" if mr >= 56 else "<56"
        pipe = "p3" if x[i] < 800 else "p4"
        states.append((F[i], band, pipe))
Fs = np.array([s[0] for s in states])
bands = np.array([s[1] for s in states])
pipes = np.array([s[2] for s in states])
hi_states = []
for call in ("000", "001", "002"):
    t, r = load_trace(call)
    F = np.load(f"work/F_{call}.npy")
    ok = np.load(f"work/ok_{call}.npy")
    Q0, _ = head(w0, F)
    hi_states.append(F[ok & (Q0.max(1) >= 15)])
Fh = np.concatenate(hi_states)
Q0h = head(w0, Fh)[0].argmax(1)
HOLD = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0], bool)
for cfg in [tuple(float(v) for v in c.split(",")) for c in sys.argv[1:]]:
    w = dict((k, v.copy()) for k, v in w0.items())
    for h in U:
        for a, b in zip((1, 2, 3, 4), cfg):
            w["9.weight"][a, h] += np.float32(b)
    Q, _ = head(w, Fs)
    rel = ~HOLD[Q.argmax(1)]
    parts = []
    for pp in ("p3", "p4"):
        for b in ("ground", "64-68", "56-64"):
            m = (bands == b) & (pipes == pp)
            parts.append(f"{pp} {b}: {rel[m].mean():.0%} (n={m.sum()})")
    ch = (head(w, Fh)[0].argmax(1) != Q0h).sum()
    print(f"cfg {cfg}: release rate | " + " | ".join(parts) + f" | normal decisions changed {ch}/{len(Fh)}")
