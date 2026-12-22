import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
w3 = dict(np.load("work/try3.npz"))
t, r = load("003"); L = labels(t); S, valid = stacks(t)
x = t["x_before"]; ep = t["episode"]; q0 = t["q"]; a0 = q0.argmax(1)
def trial(unit, delta, verbose=True):
    w = {k: v.copy() for k, v in w3.items()}
    w["8.weight"][7, unit] += np.float32(delta)
    q1, _ = run(w, S); a1 = q1.argmax(1); ch = (a0!=a1) & valid
    print(f"unit {unit} W8[L+A] {delta:+.3f}: changed decisions {ch.sum()}")
    if verbose:
        for i in np.flatnonzero(ch):
            print(f"    ep{ep[i]:2d} x={x[i]:5d} M@({L['mr'][i]},{L['mc'][i]}) {'ground' if L['ground'][i] else 'air'} dr={L['dr'][i]:+d} h={t['hidden'][i,unit]:5.1f} {ACT[a0[i]]} -> {ACT[a1[i]]} (margin {q0[i,a0[i]]-q0[i,a1[i]]:.2f}) [episode ends at {r['episodes'][ep[i]]['max_x']}]")
    return w
for unit, delta in ((335, -0.03), (289, -0.025), (277, -0.025)):
    trial(unit, delta)
print("---- stronger")
trial(289, -0.045)
