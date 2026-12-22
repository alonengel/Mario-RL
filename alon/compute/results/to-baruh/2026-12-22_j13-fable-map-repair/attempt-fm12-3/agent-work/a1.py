import numpy as np
from common import *
np.set_printoptions(linewidth=220, precision=3, suppress=True)
t, r = load_trace(0)
w = load_w()
print({k: (v.shape, v.dtype) for k, v in t.items()})
s, valid = stacks(t)
q, h = run(w, s)
err = np.abs(q - t["q"]).max(axis=1)
print("valid", valid.sum(), "of", len(valid), "max q err on valid", err[valid].max(), "on invalid", err[~valid].max())
herr = np.abs(h - t["hidden"]).max(axis=1)
print("hidden err valid", herr[valid].max())
# action histogram
a = t["action"]; rnd = t["random"]
print("action counts (non-random):", np.bincount(a[~rnd], minlength=12))
print("action counts (random):", np.bincount(a[rnd], minlength=12))
# per-episode summary of last 12 decisions
for e in r["episodes"]:
    m = t["episode"] == e["episode"]
    idx = np.flatnonzero(m)
    last = idx[-14:]
    print(f"ep {e['episode']:2d} max_x {e['max_x']} end {e['end']} len {e['length']} start {e['start_steps']}")
    print("   x:", t["x_before"][last])
    print("   a:", [ACT[i] + ("*" if rr else "") for i, rr in zip(a[last], rnd[last])])
