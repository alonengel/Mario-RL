import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
base = dict(np.load("work/try4.npz")); W8 = base["8.weight"]
print("W8[:,185] =", " ".join(f"{ACT[a]}:{W8[a,185]:+.3f}" for a in range(12)))
print("W8[:,204] =", " ".join(f"{ACT[a]}:{W8[a,204]:+.3f}" for a in range(12)))
for call in ("004","000"):
    t, r = load(call); L = labels(t); S, valid = stacks(t)
    H = t["hidden"]; x = t["x_before"]; ep = t["episode"]; bs = H[:,edits.BB].sum(1)
    q0, _ = run(base, S); a0 = q0.argmax(1)
    w = {k: v.copy() for k, v in base.items()}; w["8.weight"][3, 204] += np.float32(0.3)
    q1, _ = run(w, S); a1 = q1.argmax(1); ch = (a0!=a1) & valid
    out = ch & (L["mc"]>=2)
    print(f"call {call}: changed {ch.sum()}, of which Mario col >= 2: {out.sum()}  (normal regime {(out&(bs>150)).sum()}, semi {(out&(bs>=5)&(bs<=150)).sum()}, silent {(out&(bs<5)).sum()})")
    print("   outside col 0-1: old action hist", np.bincount(a0[out], minlength=12), " by x/100:", " ".join(f"{i}:{c}" for i,c in enumerate(np.bincount(x[out]//100, minlength=33)) if c))
    print("   unit 204 > 0.5 in normal regime:", ((H[:,204]>0.5)&(bs>150)).sum(), "of", (bs>150).sum())
