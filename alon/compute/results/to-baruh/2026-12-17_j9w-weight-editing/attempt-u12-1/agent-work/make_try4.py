"""Step-4 candidate = step 3 (work/try3.npz) + two edits from round 4.

N1 (no braking on/over a tall pipe; analysis work/analysis/pit1): dead unit 12 = relu(pre227 - 16) vetoes the four Left
   actions by -3.0. Among greedy-Left decisions, pre227 is at most 15.19 before pipe 3 (all pipe-2 apex brakes included)
   and at most 15.08 after x 965, but above 16 on 97 of the 99 braking decisions on/over pipe 4.
G1R (first-Goomba release at an A-held landing; analysis work/analysis/landing): dead units 5 and 6 form a capped ramp on
   unit 122 ("Goomba ahead on the ground"): R+B push = 5.75 * (relu(pre122 - 18.5) - relu(pre122 - 20.5)), i.e. 0 below
   18.5 and 11.5 from 20.5 up. Every recorded take-off has pre122 <= 18.36; the fatal A-held landings at x 271-275 have
   20.58-24.25. One release, then the network's own A press (which step 3's 122 -> A vote raises above 11.5) starts the jump.
"""
import numpy as np

w = {k: v.copy() for k, v in np.load("work/try3.npz").items()}


def copy_unit(dst, src, threshold, pushes):
    w["7.weight"][dst, :] = w["7.weight"][src, :]
    w["7.bias"][dst] = w["7.bias"][src] - np.float32(threshold)
    w["9.weight"][:, dst] = 0.0
    for a, v in pushes.items():
        w["9.weight"][a, dst] = np.float32(v)


copy_unit(12, 227, 16.0, {6: -3.0, 7: -3.0, 8: -3.0, 9: -3.0})
copy_unit(5, 122, 18.5, {3: 5.75})
copy_unit(6, 122, 20.5, {3: -5.75})
assert all(v.dtype == np.float32 for v in w.values())
np.savez("work/try4.npz", **w)

t3 = dict(np.load("work/try3.npz"))
for name, f in (("nobrake", "work/analysis/pit1/cand_nobrake.npz"), ("G1R", "work/analysis/landing/cand_G1R.npz")):
    c = dict(np.load(f))
    for k in t3:
        idx = np.flatnonzero(c[k].ravel() != t3[k].ravel())
        if idx.size:
            print(f"{name} {k}: {idx.size} entries differ from try3; identical in try4: "
                  f"{np.array_equal(c[k].ravel()[idx], w[k].ravel()[idx])}")
b = dict(np.load("base.npz"))
print("protected arrays identical to base:", all(np.array_equal(w[k], b[k]) for k in b if k[0] in "024"))
