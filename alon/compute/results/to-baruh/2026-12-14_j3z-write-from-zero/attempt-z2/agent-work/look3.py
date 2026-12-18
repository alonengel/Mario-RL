import numpy as np
t = np.load("log/calls/000/trace.npz")
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
CH = np.array(list(".#eM"))
show = lambda p: "\n".join("".join(CH[row]) for row in p)
print("frames with non-solid ground cells:", int((pic[:, 11:13, :] != 1).any(axis=(1, 2)).sum()))
print("classes in rows 11,12:", np.unique(pic[:, 11:13, :]))
# big mario ever?
nm = (pic == 3).sum(axis=(1, 2))
print("mario cell count hist", np.unique(nm, return_counts=True))
# where are enemies relative to rows
ys, = np.nonzero((pic == 2).any(axis=(1, 2)))
er = np.concatenate([np.nonzero(pic[i] == 2)[0] for i in ys])
print("enemy rows hist", np.unique(er, return_counts=True))
# show some frames around pipes: ep 4 steps 725..740
for e, s0, s1 in [(4, 724, 742)]:
    for i in np.flatnonzero((ep == e) & (step >= s0) & (step <= s1)):
        print(f"--- ep {e} step {step[i]} x {x[i]} act {act[i]} rnd {rnd[i]}")
        print(show(pic[i]))
