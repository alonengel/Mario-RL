"""Offline verification of two hand-designed edits (exact recompute from cached conv features):
 E1: 9.bias[1..4] += 1.0                          (global rightward prior; same argmax effect as non-right -1.0)
 E2: 9.weight[1..4, 349] += 0.04, 9.weight[1..4, 322] += 0.04   (rightward bonus gated by stuck units)
Q_new = q_recorded + (Q_edit - Q_base) where both recomputed from feat (removes float16 feature error)."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
feat, exact, idx = load_feat()
w0 = load_w()
Q0, H0 = q_from_feat(feat, w0)
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase, reg = c["phase"], c["reg"]
cat = category(q.max(1))
g = ~rnd
old = q.argmax(1)


def edit_E1(w):
    w = {k: v.copy() for k, v in w.items()}
    w["9.bias"][[1, 2, 3, 4]] += np.float32(1.0)
    return w


def edit_E2(w):
    w = {k: v.copy() for k, v in w.items()}
    for h in (349, 322):
        w["9.weight"][[1, 2, 3, 4], h] += np.float32(0.04)
    return w


for name, fn in (("E1 global b9[R*]+1.0", edit_E1), ("E2 gated W9[R*,349/322]+0.04", edit_E2)):
    w1 = fn(w0)
    # since only layer 9 changes, hidden is unchanged: Q1 - Q0 = H0 @ dW9.T + db9
    dW = w1["9.weight"] - w0["9.weight"]
    db = w1["9.bias"] - w0["9.bias"]
    dQ = H0 @ dW.T + db
    qn = q + dQ
    new = qn.argmax(1)
    ch = (new != old) & g
    print(f"\n######## {name}: L1 size of edit = {np.abs(dW).sum() + np.abs(db).sum():.3f}")
    shift = dQ[:, RIGHT].mean(1) - dQ[:, NONRIGHT].mean(1)
    for cc in (2, 1, 0):
        mk = g & (cat == cc)
        print(f"  {CATN[cc]:13s}: margin shift p5/p50/p95 = {np.percentile(shift[mk],5):.2f}/{np.median(shift[mk]):.2f}/{np.percentile(shift[mk],95):.2f};"
              f" changed {ch[mk].sum()}/{mk.sum()} ({ch[mk].mean()*100:.1f}%)")
        if ch[mk].sum():
            ho = np.bincount(old[ch & mk], minlength=12)
            hn = np.bincount(new[ch & mk], minlength=12)
            print("      old:", {NAMES[a]: int(ho[a]) for a in range(12) if ho[a]}, "\n      new:", {NAMES[a]: int(hn[a]) for a in range(12) if hn[a]})
            aa = HAS_A[old[ch & mk]], HAS_A[new[ch & mk]]
            print(f"      A-status: A->A {int((aa[0] & aa[1]).sum())}, A->noA {int((aa[0] & ~aa[1]).sum())}, noA->A {int((~aa[0] & aa[1]).sum())}, noA->noA {int((~aa[0] & ~aa[1]).sum())};"
                  " by phase " + str({p: int((ch & mk & (phase == p)).sum()) for p in "GUD?"}))
    print("  normal+interm changes by region:")
    mk = g & (cat >= 1)
    for r in sorted(set(reg)):
        mm = mk & (reg == r)
        if ch[mm].sum():
            ho = np.bincount(old[ch & mm], minlength=12)
            hn = np.bincount(new[ch & mm], minlength=12)
            print(f"    {r:24s} {ch[mm].sum():4d}/{mm.sum():4d}  old " + ",".join(f"{NAMES[a]}:{ho[a]}" for a in np.argsort(-ho)[:3] if ho[a]) +
                  "  new " + ",".join(f"{NAMES[a]}:{hn[a]}" for a in np.argsort(-hn)[:3] if hn[a]))
    print("  stuck decisions per episode (changed/total -> new greedy distribution):")
    mk = g & (cat == 0)
    for e in np.unique(ep[mk]):
        mm = mk & (ep == e)
        if mm.sum() < 20:
            continue
        hn = np.bincount(new[mm], minlength=12)
        print(f"    ep {e:2d} x~{np.bincount(x[mm]).argmax()}: {ch[mm].sum():4d}/{mm.sum():4d}  " +
              ",".join(f"{NAMES[a]}:{hn[a]}" for a in np.argsort(-hn)[:4] if hn[a]))
    # first changed decision in each episode (where trajectories would start to diverge)
    print("  first changed greedy decision per episode (step, x, maxQ, old->new):")
    s = []
    for e in range(30):
        m = np.flatnonzero(ch & (ep == e))
        if len(m):
            i = m[0]
            s.append(f"ep{e}:{st[i]}/{x[i]}/{q[i].max():.0f}/{NAMES[old[i]]}->{NAMES[new[i]]}")
        else:
            s.append(f"ep{e}:none")
    print("   " + "  ".join(s))
