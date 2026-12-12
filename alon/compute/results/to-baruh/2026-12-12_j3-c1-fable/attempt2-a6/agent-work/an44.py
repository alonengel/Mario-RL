import numpy as np, sys
t = np.load("log/calls/002/trace.npz")
ep = t["episode"]; x = t["x_before"]; q = t["q"]; a = t["action"]; r = t["random"]
h = np.load("work/h_002.npy")
lo, hi = int(sys.argv[1]), int(sys.argv[2])
for e in [int(v) for v in sys.argv[3].split(",")]:
    m = np.flatnonzero((ep == e) & (x >= lo) & (x <= hi))
    out = []; last = None; rep = 0
    for i in m:
        act = ("J" if a[i] else "o") if r[i] else str(a[i])
        if last is not None and x[i] == last: rep += 1
        else:
            if rep: out.append(f"[+{rep} stalled]"); rep = 0
        if last is None or x[i] != last or rep <= 2:
            out.append(f"{x[i]}/h{h[i] if h[i] >= 0 else '?'}/{q[i,1]-q[i,0]:+.1f}/{act}")
        last = x[i]
    if rep: out.append(f"[+{rep} stalled]")
    print(f"ep{e:2d}: " + " ".join(out))
