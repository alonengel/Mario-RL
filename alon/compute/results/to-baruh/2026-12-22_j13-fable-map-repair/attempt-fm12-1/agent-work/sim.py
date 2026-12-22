"""Offline: which recorded decisions would change under an edited network (no game is played)."""
import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
def compare(call, w_new, w_old=None, verbose=True):
    t, r = load(call); L = labels(t)
    S, valid = stacks(t)
    q_new, h_new = run(w_new, S)
    q_old = t["q"]; H = t["hidden"]
    import edits
    bs = H[:,edits.BB].sum(1)
    a_old = q_old.argmax(1); a_new = q_new.argmax(1)
    ch = (a_old != a_new) & valid
    dr = L["dr"]; has = L["has_m"]
    silent = bs < 5; normal = bs > 150; semi = ~silent & ~normal
    cls = {"descA": has&(dr>0)&L["air"], "jland": has&(dr>0)&L["ground"], "ground": has&(dr==0)&L["ground"], "asc": has&(dr<0), "apex": has&(dr==0)&L["air"]}
    if verbose:
        print(f"changed greedy decisions: {ch.sum()} of {valid.sum()} ({ch.mean():.1%})")
        for rn, rm in (("silent",silent),("semi",semi),("normal",normal)):
            print(f"  {rn:6s}: n={rm.sum():5d} changed={ (ch&rm).sum():5d}")
            for cn, cm in cls.items():
                mm = rm & cm & valid
                if mm.sum()==0: continue
                print(f"     {cn:6s} n={mm.sum():5d} changed={(ch&mm).sum():4d} | old {np.bincount(a_old[mm], minlength=12)} | new {np.bincount(a_new[mm], minlength=12)}")
    return t, L, q_new, a_old, a_new, ch
