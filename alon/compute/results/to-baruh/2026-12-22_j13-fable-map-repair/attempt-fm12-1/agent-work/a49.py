import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
base = dict(np.load("work/trial1.npz"))
t, r = load("007"); L = labels(t); S, valid = stacks(t)
x = t["x_before"]; ep = t["episode"]; H = t["hidden"]; bs = H[:,edits.BB].sum(1)
q0, _ = run(base, S); a0 = q0.argmax(1)
w = {k: v.copy() for k, v in base.items()}; w["8.weight"][4, 487] += np.float32(0.045)
q1, _ = run(w, S); a1 = q1.argmax(1); ch = (a0!=a1) & valid
def summarize(m, name):
    seen = {}
    for i in np.flatnonzero(m): seen.setdefault(t["picture"][i].tobytes(), []).append(i)
    print(f"{name}: {m.sum()} decisions, {len(seen)} distinct pictures")
    for key, ii in sorted(seen.items(), key=lambda kv: -len(kv[1]))[:14]:
        i = ii[0]
        act_units = [(int(h), round(float(H[i,h]),1)) for h in np.flatnonzero(H[i]>0.3)][:8]
        print(f"   n={len(ii):4d} ep{ep[i]:2d} x={x[i]} M@({L['mr'][i]},{L['mc'][i]}) {'G' if L['ground'][i] else 'a'} same4={int(L['same4'][i])} {ACT[a0[i]]}->{ACT[a1[i]]} margin {q0[i,a0[i]]-q0[i,a1[i]]:.2f} | units {act_units}")
summarize(ch & (x<1000), "changed at pipes (x<1000)")
summarize(ch & (x>=2190) & (x<=2235), "changed in the valley (x 2190-2235)")
summarize(ch & (x>=2236), "changed later (x>2235)")
