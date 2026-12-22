"""Jump starts in the step-1 trace: where does Mario take off, and what is ahead of him at that moment?"""
import numpy as np
from common import *
from desc import describe_all
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = 1
t, r = load_trace(call)
d = describe_all(t)
ep, st, a, rnd = t["episode"], t["step"], t["action"], t["random"]
J = [2, 4, 5, 7, 9]
n = len(a)
# take-off: on ground now (row r), next recorded frame of same episode has Mario higher, and this action has A
takeoff = np.zeros(n, bool)
for i in range(n - 1):
    if ep[i + 1] == ep[i] and d["ground"][i] and d["mr"][i + 1] >= 0 and d["mr"][i + 1] < d["mr"][i] and a[i] in J:
        takeoff[i] = True
print("take-offs:", takeoff.sum(), " random-action take-offs:", (takeoff & rnd).sum())
cat = np.full(n, "", dtype=object)
for i in np.flatnonzero(takeoff):
    c = []
    if d["e_dx"][i] <= 3: c.append("enemy<=3")
    elif d["e_dx"][i] <= 6: c.append("enemy4-6")
    if d["wall_dx"][i] <= 1: c.append("wall1")
    elif d["wall_dx"][i] <= 3: c.append("wall2-3")
    if d["mr"][i] == 10 and d["pit_dx"][i] <= 1: c.append("pit1")
    elif d["mr"][i] == 10 and d["pit_dx"][i] <= 2: c.append("pit2")
    elif d["mr"][i] == 10 and d["pit_dx"][i] <= 6: c.append("pit3-6")
    if d["e_any"][i] <= 6 and d["e_dx"][i] > 6: c.append("enemy-other-row<=6")
    if d["mr"][i] != 10: c.append("elevated")
    cat[i] = "+".join(c) if c else "nothing"
import collections
cnt = collections.Counter(cat[takeoff])
for k, v in cnt.most_common():
    print(f"  {v:4d}  {k}")
# examples of 'nothing'
idx = np.flatnonzero(takeoff & (cat == "nothing") & ~rnd)
print("\nnon-random take-offs with nothing ahead:", len(idx), "| by x zone:", np.histogram(t["x_before"][idx], bins=np.arange(0, 3300, 300))[0])
rng = np.random.default_rng(0)
for i in rng.choice(idx, min(8, len(idx)), replace=False):
    q = t["q"][i]; o = np.argsort(-q)[:4]
    print(f"\nep {ep[i]} step {st[i]} x {t['x_before'][i]} action {ACT[a[i]]} | " + ", ".join(f"{ACT[k]} {q[k]:.2f}" for k in o))
    print(show(t["picture"][i]))
