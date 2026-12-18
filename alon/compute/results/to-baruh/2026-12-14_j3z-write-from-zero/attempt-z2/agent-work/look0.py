import numpy as np, sys
t = np.load("log/calls/000/trace.npz")
print({k: (t[k].shape, t[k].dtype) for k in t.files})
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
CH = np.array(list(".#eM"))
def show(p):
    return "\n".join("".join(CH[row]) for row in p)
# episode 0: print every few frames
for e in [0]:
    idx = np.flatnonzero(ep == e)
    print("episode", e, "n", len(idx), "steps", step[idx[0]], step[idx[-1]])
    for i in idx[::3]:
        print(f"--- step {step[i]} x {x[i]} act {act[i]} rnd {rnd[i]}")
        print(show(pic[i]))
# stats on Mario's cell
rows, cols = [], []
for i in range(len(ep)):
    ys, xs = np.nonzero(pic[i] == 3)
    if len(ys):
        rows.append(ys.max()); cols.append(xs[0])
    else:
        rows.append(-1); cols.append(-1)
rows, cols = np.array(rows), np.array(cols)
print("mario col hist", np.unique(cols, return_counts=True))
print("mario row hist", np.unique(rows, return_counts=True))
# col as function of x
for lo in range(0, 700, 40):
    m = (x >= lo) & (x < lo + 40)
    if m.any():
        print(lo, np.unique(cols[m], return_counts=True))
