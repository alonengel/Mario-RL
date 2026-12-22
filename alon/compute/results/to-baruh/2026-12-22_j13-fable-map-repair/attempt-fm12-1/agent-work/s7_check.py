import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
base = dict(np.load(sys.argv[2]))
unit = int(sys.argv[3]); row = int(sys.argv[4]); delta = float(sys.argv[5])
call = sys.argv[1]
t, r = load(call); L = labels(t); S, valid = stacks(t)
x = t["x_before"]; ep = t["episode"]; H = t["hidden"]
q0, _ = run(base, S); a0 = q0.argmax(1)
w = {k: v.copy() for k, v in base.items()}
w["8.weight"][row, unit] += np.float32(delta)
q1, _ = run(w, S); a1 = q1.argmax(1); ch = (a0!=a1) & valid
print(f"call {call}: unit {unit} W8[{ACT[row]}] {delta:+.3f}: changed decisions {ch.sum()} of {valid.sum()}")
import edits
bs = H[:,edits.BB].sum(1)
print("  by regime: silent", (ch&(bs<5)).sum(), " semi", (ch&(bs>=5)&(bs<=150)).sum(), " normal", (ch&(bs>150)).sum())
print("  by Mario col:", np.bincount(L["mc"][ch & (L["mc"]>=0)], minlength=12))
print("  old actions:", np.bincount(a0[ch], minlength=12))
shown = 0
seen = set()
for i in np.flatnonzero(ch):
    key = t["picture"][i].tobytes()
    if key in seen: continue
    seen.add(key)
    if shown < 40:
        print(f"    ep{ep[i]:2d} x={x[i]:5d} M@({L['mr'][i]},{L['mc'][i]}) {'G' if L['ground'][i] else 'a'} bs={bs[i]:5.1f} h={H[i,unit]:5.1f} {ACT[a0[i]]} -> {ACT[a1[i]]} (margin {q0[i,a0[i]]-q0[i,a1[i]]:.2f})")
        shown += 1
print("  unique changed pictures:", len(seen))
