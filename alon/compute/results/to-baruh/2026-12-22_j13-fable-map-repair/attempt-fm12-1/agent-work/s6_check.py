import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
w3 = dict(np.load("work/try3.npz"))
t, r = load("003"); L = labels(t); S, valid = stacks(t)
x = t["x_before"]; ep = t["episode"]; q0 = t["q"]; a0 = q0.argmax(1); H = t["hidden"]
A = [2,4,5,7,9]
def trial(units, delta):
    w = {k: v.copy() for k, v in w3.items()}
    for u in units:
        for a in A: w["8.weight"][a, u] += np.float32(delta)
    q1, _ = run(w, S); a1 = q1.argmax(1); ch = (a0!=a1) & valid
    print(f"units {units} A-actions {delta:+.3f} each: changed decisions {ch.sum()}")
    for i in np.flatnonzero(ch):
        print(f"    ep{ep[i]:2d} x={x[i]:5d} M@({L['mr'][i]},{L['mc'][i]}) {'ground' if L['ground'][i] else 'air'} dr={L['dr'][i]:+d} sum_h={H[i,units].sum():5.1f} {ACT[a0[i]]} -> {ACT[a1[i]]} (margin {q0[i,a0[i]]-q0[i,a1[i]]:.2f}) [ends {r['episodes'][ep[i]]['max_x']}]")
trial([178,150,37,94], -0.06)
