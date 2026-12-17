"""Step-3 candidate = step 2 (work/try2.npz) + two edits from round 3.

P1 (Goomba pair after pit 2; analysis work/analysis/pairs): the network's own "Goomba ahead on the ground" unit 122 votes
   for A (a jump with no direction, which keeps the running speed and is the jump the network vetoes least there):
   9.weight[5, 122] += 0.6. To keep step 2's first-Goomba release (unit 10) winning where unit 122 is strong
   (h122 14.5-17.2 at those landings), unit 10's R+B push is raised: 9.weight[3, 10] = 2.0 -> 10.0.
P2 (descent behind a tall pipe; analysis work/analysis/lateleft cand_ll_tall): dead unit 4 = relu(pre230 - 31), vetoes
   the four Left actions by -2.0. Unit 230 ("in the air behind a tall pipe") exceeds 31 only in the descents after pipe
   3 / pipe 4; its maximum before pipe 3 is 29.4.
"""
import numpy as np

w = {k: v.copy() for k, v in np.load("work/try2.npz").items()}
# P1
w["9.weight"][5, 122] += np.float32(0.6)
w["9.weight"][3, 10] = np.float32(10.0)
# P2
w["7.weight"][4, :] = w["7.weight"][230, :]
w["7.bias"][4] = w["7.bias"][230] - np.float32(31.0)
w["9.weight"][:, 4] = 0.0
for a in (6, 7, 8, 9):
    w["9.weight"][a, 4] = np.float32(-2.0)
assert all(v.dtype == np.float32 for v in w.values())
np.savez("work/try3.npz", **w)

t2 = dict(np.load("work/try2.npz"))
for name, f in (("pair122a", "work/analysis/pairs/cand_pair122a.npz"), ("ll_tall", "work/analysis/lateleft/cand_ll_tall.npz")):
    c = dict(np.load(f))
    for k in t2:
        idx = np.flatnonzero(c[k].ravel() != t2[k].ravel())
        if idx.size:
            print(f"{name} {k}: {idx.size} entries differ from try2; identical in try3: "
                  f"{np.array_equal(c[k].ravel()[idx], w[k].ravel()[idx])}")
b = dict(np.load("base.npz"))
print("protected arrays identical to base:", all(np.array_equal(w[k], b[k]) for k in b if k[0] in "024"))
