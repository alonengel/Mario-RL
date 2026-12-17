import numpy as np, sys
sys.path.insert(0, "work")
from common import *
call, path = sys.argv[1], sys.argv[2]; eps = [int(e) for e in sys.argv[3].split(",")]; k = int(sys.argv[4])
t, r = load_trace(call)
w0 = dict(np.load(f"log/calls/{call}/weights.npz")); w1 = dict(np.load(path))
F = np.load(f"work/F_{call}.npy"); ok = np.load(f"work/ok_{call}.npy")
Q0, H0 = head(w0, F); Q1, H1 = head(w1, F)
ep, x, a, rnd = t["episode"], t["x_before"], t["action"], t["random"]
S = H0[:, [322, 349, 432, 379, 367]].sum(1)
for e in eps:
    idx = np.flatnonzero(ep == e)[-k:]
    print(f"ep {e:2d}: " + " ".join(f"{x[i]}:{NAMES[a[i]]}{'*' if rnd[i] else ''}>{NAMES[Q1[i].argmax()]}[{S[i]:.0f}]" for i in idx))
