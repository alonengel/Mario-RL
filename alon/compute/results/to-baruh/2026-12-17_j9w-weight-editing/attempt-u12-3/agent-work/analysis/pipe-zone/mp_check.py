"""Where is the Mario-top estimate missing? Per episode counts and examples."""
import numpy as np

from pz import HERE, load_trace

t, _ = load_trace(0)
mp = np.load(HERE / "mario_pos.npz")
x = t["x_before"]
ep = t["episode"]
sel = (x >= 520) & (x <= 980)
miss = sel & ~np.isfinite(mp["top"])
for e in range(30):
    rows = np.flatnonzero(ep == e)
    m = miss[rows]
    if m.sum():
        ps = np.flatnonzero(m)
        xs = x[rows][ps]
        vals, cnt = np.unique(xs, return_counts=True)
        o = np.argsort(-cnt)[:6]
        print(f"ep {e}: missing {m.sum()} of {sel[rows].sum()} zone rows; first pos {ps[:8].tolist()} common x {list(zip(vals[o].tolist(), cnt[o].tolist()))}")
