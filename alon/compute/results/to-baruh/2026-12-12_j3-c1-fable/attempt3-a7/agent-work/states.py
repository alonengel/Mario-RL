import sys
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
call = int(sys.argv[1])
t = np.load(f"log/calls/{call:03d}/trace.npz"); f = np.load(f"work/feats_{call:03d}.npz")
ep, xb, q, act, rnd = t["episode"], t["x_before"], t["q"], t["action"], t["random"]
hid = t["hidden"].astype(np.float32)
w = dict(np.load(f"log/calls/{call:03d}/weights.npz")); dW = w["9.weight"][1]-w["9.weight"][0]
row = f["mrow"].astype(int).copy(); row[row < 0] = 66
N = len(ep)
state = np.full(N, -1)   # 0 ground, 1 rising, 2 falling, 3 apex/flat-air
for i in range(1, N):
    if ep[i] != ep[i-1]: continue
    a, b = row[i-1], row[i]
    if a >= 66 and b >= 66: state[i] = 0
    elif b < a - 1: state[i] = 1
    elif b > a + 1: state[i] = 2
    else: state[i] = 3
d = q[:,1]-q[:,0]
names = ["ground", "rising", "falling", "air-flat"]
for s in range(4):
    m = state == s
    print(f"{names[s]:9s} n={m.sum():5d} mean d {d[m].mean():+.2f} median {np.median(d[m]):+.2f} frac d>0 {np.mean(d[m]>0):.2f}  |d|<0.5: {np.mean(np.abs(d[m])<0.5):.2f}")
np.save(f"work/state_{call:03d}.npy", state)
units = [376,375,205,448,416,398,362,196,5,485,374,442,483,290,489,122,277,342,172,170,244,13,67,387,214,407,161,15,159,34,282,207,344,472,432]
print("unit  diff   act-frac  | mean contribution by state: ground rising falling air-flat")
for h in units:
    c = hid[:,h]*dW[h]
    print(f"{h:4d} {dW[h]:+5.2f}   {np.mean(hid[:,h]>0):.2f}     " + "  ".join(f"{c[state==s].mean():+6.2f}" for s in range(4)) + "   frac active: " + " ".join(f"{np.mean(hid[state==s,h]>0):.2f}" for s in range(4)))
