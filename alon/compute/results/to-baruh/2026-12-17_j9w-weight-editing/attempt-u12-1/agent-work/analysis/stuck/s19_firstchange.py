"""Where would each episode first diverge from the baseline under a candidate edit?
Only the first changed greedy decision of an episode is certain to be visited; after it the trajectory differs.
If it comes after the episode already reached its final max x, the edit cannot lower that episode's score
(the score is max x); if it comes earlier, the episode is at risk (and may also gain).
Random (forced) decisions are skipped: a changed greedy choice on a forced step has no effect.
Rows whose 4-picture stack was not fully recorded (first 3 decisions after the random start) are not replayed.
Usage: python work/analysis/stuck/s19_firstchange.py CAND [CAND ...]"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from slib import load, qnew, base, SHORT  # noqa: E402
from cands import CANDS  # noqa: E402

D = load(0)
res, tr = D["res"], D["tr"]
rnd = tr["random"][D["rows"]]
g0 = D["Q"].argmax(1)
for name in sys.argv[1:]:
    w = CANDS[name]({k: v.copy() for k, v in base().items()})
    Qn = qnew(w["9.weight"], w["9.bias"], D["H"])
    g1 = Qn.argmax(1)
    ch = (g0 != g1) & ~rnd
    print(f"=== {name}")
    safe, risk, none = [], [], []
    for e in range(30):
        m = np.flatnonzero(D["ep"] == e)
        mx = res["episodes"][e]["max_x"]
        reach_rows = m[D["xb"][m] >= mx - 2]
        reach_step = D["st"][reach_rows[0]] if len(reach_rows) else 10**9
        c = m[ch[m]]
        if len(c) == 0:
            none.append(e)
            continue
        i = c[0]
        when = "AFTER max" if D["st"][i] >= reach_step else "BEFORE max"
        (safe if when == "AFTER max" else risk).append(e)
        print(f"  ep {e:2d} max {mx:4d} ({res['episodes'][e]['end']:10s}) first change step {D['st'][i]:4d} x {D['xb'][i]:4d} {D['lab'][i]:8s} "
              f"qmax {D['Q'][i].max():6.2f} {SHORT[g0[i]]:>3s}->{SHORT[g1[i]]:<3s} [{when}; max reached at step {reach_step}]")
    print(f"  no change: {none}\n  first change after max reached (no downside): {safe}\n  first change before max reached (at risk): {risk}")
