import numpy as np, sys
t = np.load("log/calls/000/trace.npz")
ep, step, x, act, rnd, pic = t["episode"], t["step"], t["x_before"], t["action"], t["random"], t["picture"]
def mario(p):
    ys, xs = np.nonzero(p == 3)
    return (int(ys.max()), int(xs[0])) if len(ys) else (-1, -1)
M = np.array([mario(p) for p in pic])
# all presses: print row sequence for following 16 decisions
n = len(ep)
cnt = 0
for i in range(n):
    if act[i] == 1 and (i == 0 or act[i-1] == 0 or ep[i-1] != ep[i]):
        j = i
        seq = []
        while j < n and ep[j] == ep[i] and j < i + 18:
            seq.append(f"{M[j][0]}{'A' if act[j] else ''}")
            j += 1
        xs = [int(x[k]) for k in range(i, min(j, i + 18))]
        print(f"ep {ep[i]:2d} st {step[i]:4d} x {x[i]:4d}  rows: {' '.join(seq)}   dx: {[xs[k+1]-xs[k] for k in range(len(xs)-1)]}")
        cnt += 1
print(cnt)
