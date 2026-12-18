import numpy as np, sys
call = sys.argv[1]; delta = float(sys.argv[2]); eps = [int(v) for v in sys.argv[3].split(",")]
t = np.load(f"log/calls/{call}/trace.npz"); L = np.load(f"work/loc_{call}.npz")
ep = t["episode"]; st = t["step"]; x = t["x_before"]; q = t["q"].astype(float); a = t["action"]; r = t["random"]
A = [2, 4, 5, 7, 9]; NA = [0, 1, 3, 6, 8, 10, 11]
gap = q[:, A].max(1) - q[:, NA].max(1)
for e in eps:
    m = np.flatnonzero(ep == e)
    out = []
    for i in m:
        if r[i]: s = "*"
        elif gap[i] > delta: s = "A"          # stays A
        elif gap[i] > 0: s = "a"              # A now, would flip to non-A
        else: s = "."
        out.append(s)
    # print as rows of x ranges
    print(f"ep {e}: 'A' strong A, 'a' weak A (flips with delta={delta}), '.' non-A, '*' random")
    for k in range(0, len(m), 60):
        print(f"  x{x[m[k]]:5d}  " + "".join(out[k:k + 60]))
