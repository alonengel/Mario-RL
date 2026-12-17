"""Global A-release prior check: b9[R+B] += s. Which decisions flip, by vertical phase and A context."""
import numpy as np
from common import *

t = load_trace()
q, x, ep, st, act, rnd = t["q"], t["x_before"], t["episode"], t["step"], t["action"], t["random"]
c = np.load(ROOT / "work" / "agents" / "action-prior" / "context.npz")
phase, reg = c["phase"], c["reg"]
cat = category(q.max(1))
g = ~rnd
old = q.argmax(1)
A = HAS_A[act]
same_p = np.r_[False, ep[1:] == ep[:-1]]
prvA = np.r_[False, A[:-1]] & same_p
prv_phase = np.concatenate([np.array(["?"]), phase[:-1]])
land = (phase == "G") & (prv_phase == "D") & same_p
s = 0.6
d = np.zeros(12, np.float32)
d[3] = s
new = (q + d).argmax(1)
ch = (new != old) & g
print(f"b9[R+B] += {s}")
for cc in (2, 1, 0):
    mk = g & (cat == cc)
    print(f"  {CATN[cc]}: changed {ch[mk].sum()}/{mk.sum()} ({ch[mk].mean()*100:.1f}%)")
mk = g & (cat >= 1) & ch
print("normal+interm flips by phase and old action:")
for p in "GUD?":
    mm = mk & (phase == p)
    ho = np.bincount(old[mm], minlength=12)
    print(f"  {p}: {mm.sum():4d}  old " + ", ".join(f"{NAMES[a]}:{ho[a]}" for a in np.argsort(-ho)[:5] if ho[a]) +
          f"  | A->noA (release) {int((HAS_A[old[mm]]).sum())}")
mm = mk & (phase == "G")
print("  G flips: landing frames", int((mm & land).sum()), "; prev A held", int((mm & prvA).sum()), "; prev A released (delays a jump start)", int((mm & ~prvA & HAS_A[old]).sum()))
mm = mk & (phase == "U")
print("  U flips that release A during ascent (cut jump):", int((mm & HAS_A[old]).sum()), "of U decisions with A chosen:", int((g & (cat >= 1) & (phase == 'U') & HAS_A[old]).sum()))
