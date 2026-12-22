"""How the greedy action would change under simple restrictions of the action set (offline, on recorded states)."""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
t, r = load_trace(0)
d = describe_all(t)
q = t["q"]; g = q.argmax(1)
keep = (d["mr"] >= 0) & (t["step"] < 400)
print("greedy hist (first 400 steps of each episode):", np.bincount(g[keep], minlength=12), "n", keep.sum())
gr = d["ground"]
cats = {
    "ground clear": gr & (d["e_dx"] > 6) & (d["wall_dx"] > 3) & (d["pit_dx"] > 3),
    "ground enemy dx 1": gr & (d["e_dx"] == 1), "ground enemy dx 2": gr & (d["e_dx"] == 2), "ground enemy dx 3": gr & (d["e_dx"] == 3),
    "ground enemy dx 4": gr & (d["e_dx"] == 4), "ground enemy dx 5": gr & (d["e_dx"] == 5), "ground enemy dx 6": gr & (d["e_dx"] == 6),
    "ground wall dx 1": gr & (d["wall_dx"] == 1), "ground wall dx 2": gr & (d["wall_dx"] == 2), "ground wall dx 3": gr & (d["wall_dx"] == 3),
    "ground pit dx 1": gr & (d["pit_dx"] == 1) & (d["mr"] == 10), "ground pit dx 2": gr & (d["pit_dx"] == 2) & (d["mr"] == 10),
    "ground pit dx 3": gr & (d["pit_dx"] == 3) & (d["mr"] == 10), "ground pit dx 4": gr & (d["pit_dx"] == 4) & (d["mr"] == 10),
    "air rising": ~gr & (d["dr"] < 0), "air falling": ~gr & (d["dr"] > 0), "air same": ~gr & (d["dr"] == 0),
}
def restricted(allowed):
    qq = np.full_like(q, -1e9); qq[:, allowed] = q[:, allowed]
    return qq.argmax(1)
gR = restricted([1, 2, 3, 4])
print("\ncategory: full greedy hist | right-only greedy hist [R, R+A, R+B, R+A+B]")
for name, m in cats.items():
    m = m & keep
    print(f"{name:20s} n={m.sum():4d} | {np.bincount(g[m], minlength=12)} | {np.bincount(gR[m], minlength=5)[1:]}")
# margins among right actions
qr = q[:, [1, 2, 3, 4]]
jr = np.maximum(qr[:, 1], qr[:, 3]) - np.maximum(qr[:, 0], qr[:, 2])
print("\nright-only: jump minus no-jump margin pct(10,25,50,75,90)")
for name, m in cats.items():
    m = m & keep
    if m.sum():
        print(f"{name:20s} {np.percentile(jr[m], [10, 25, 50, 75, 90])}")
