"""G1 timing table: for every episode, Mario's state at the first decision with x >= 236 (the take-off zone),
the A-preference of the network there, and the outcome at the first Goomba.
Usage: python work/analysis/enemies/g1_timing.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
rows = []
for e in range(30):
    m = np.flatnonzero(tr["episode"] == e)
    r = res["episodes"][e]
    k = [i for i in m if tr["x_before"][i] >= 236]
    if not k:
        continue
    i = k[0]
    died = r["max_x"] < 330
    # decisions in the zone x 236..262 while airborne & greedy A / chosen A
    zone = [j for j in m if 236 <= tr["x_before"][j] <= 262]
    airA = [j for j in zone if z["airborne"][j] and HA[tr["action"][j]]]
    st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
    first_x = int(tr["x_before"][m[0]])
    rows.append((e, died, st, int(tr["x_before"][i]), int(z["mario_row_bottom"][i]), len(airA), r["start_steps"], first_x))
    print(f"ep {e:2d} {'DIED' if died else 'pass'} | at first x>=236: x {tr['x_before'][i]} state {st} feet {z['mario_row_bottom'][i]:3d}"
          f" aPref {z['a_pref'][i]:6.2f} | zone decisions airborne with A: {[(int(tr['step'][j]), int(tr['x_before'][j]), NAMES[tr['action'][j]] + ('*' if tr['random'][j] else '')) for j in airA]}"
          f" | start_steps {r['start_steps']:2d} first recorded x {first_x}")
died = np.array([r[1] for r in rows])
air_press = np.array([r[5] > 0 for r in rows])
print("\nA pressed while airborne in the zone x 236..262 (any decision, incl. random):")
print("  died:", int((died & air_press).sum()), "/", int(died.sum()), "   passed:", int((~died & air_press).sum()), "/", int((~died).sum()))
