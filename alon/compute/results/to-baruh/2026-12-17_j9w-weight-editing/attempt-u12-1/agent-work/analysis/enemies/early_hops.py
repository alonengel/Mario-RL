"""Early hops (jump starts at x < 236) of every episode: x, A preference at the jump start, A-hold length,
landing x and A state at the landing, and the G1 outcome.
Usage: python work/analysis/enemies/early_hops.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
act = tr["action"]
allhops = []
for e in range(30):
    m = np.flatnonzero(tr["episode"] == e)
    died = res["episodes"][e]["max_x"] < 330
    out = []
    for k, i in enumerate(m):
        x = tr["x_before"][i]
        if x >= 236:
            break
        # a jump start = A newly pressed while on the ground or landing, followed by a rise
        if HA[act[i]] and z["a_held_prev"][i] == 0 and (z["on_ground"][i] or z["landing"][i]):
            j = k
            while j < len(m) and HA[act[m[j]]]:
                j += 1
            hold = j - k
            # landing: first on_ground row after at least 2 airborne rows
            land = None
            air = 0
            for kk in range(k + 1, min(k + 25, len(m))):
                ii = m[kk]
                if z["airborne"][ii]:
                    air += 1
                elif z["on_ground"][ii] and air >= 2:
                    land = ii
                    break
            ls = f"land x {tr['x_before'][land]} Aheld {int(z['a_held_prev'][land])}" if land is not None else "no landing found"
            out.append(f"x {x} {NAMES[act[i]]}{'*' if tr['random'][i] else ''} aP {z['a_pref'][i]:+.2f} hold {hold} -> {ls}")
            allhops.append((e, int(x), bool(tr["random"][i]), float(z["a_pref"][i]), died))
    print(f"ep {e:2d} {'DIED' if died else 'pass'} first x {tr['x_before'][m[0]]:3d}: " + (" ; ".join(out) if out else "no early jump"))
ah = np.array([(h[3]) for h in allhops if not h[2]])
print("\npolicy (non-random) early jump starts:", len(ah), " aPref quantiles", np.round(np.quantile(ah, [0, .25, .5, .75, 1]), 2))
