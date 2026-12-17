import numpy as np, sys, time
sys.path.insert(0, "work")
from common import *
call = sys.argv[1] if len(sys.argv) > 1 else "000"
t, r = load_trace(call)
w = dict(np.load(f"log/calls/{call}/weights.npz"))
n = len(t["episode"])
idx = np.arange(n)
X, ok = stacks(t, idx)
t0 = time.time()
F = np.zeros((n, 3136), np.float32)
for s in range(0, n, 512):
    F[s:s+512] = conv_features(w, X[s:s+512])
print("conv time", time.time() - t0)
Q, H = head(w, F)
d = np.abs(Q[ok] - t["q"][ok]).max()
dh = np.abs(H[ok] - t["hidden"][ok].astype(np.float32)).max()
print("rows", n, "valid stacks", ok.sum(), "max |dQ|", d, "max |dH|", dh)
print("argmax agreement", (Q[ok].argmax(1) == t["q"][ok].argmax(1)).mean())
np.save(f"work/F_{call}.npy", F); np.save(f"work/ok_{call}.npy", ok)
