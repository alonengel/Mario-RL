import numpy as np, sys
t = dict(np.load(f"log/calls/{sys.argv[1]}/trace.npz"))
top = np.load(f"work/top_{sys.argv[1]}.npy")
eps = [int(s) for s in sys.argv[2].split(",")]; n = int(sys.argv[3])
q = t["q"]; dq = q[:, 1] - q[:, 0]
for e in eps:
    idx = np.flatnonzero(t["episode"] == e)[-n:]
    print(f"ep {e}: " + " ".join(f"{t['x_before'][i]}:{'R' if t['random'][i] else ''}{t['action'][i]}({dq[i]:+.1f})y{'' if np.isnan(top[i]) else int(top[i])}" for i in idx))
