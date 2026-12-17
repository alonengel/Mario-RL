"""First-Goomba phase (x 120..420) per episode: jumps, A-hold, landings, random actions, outcome.
Usage: python work/analysis/enemies/g1_summary.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
o = dict(np.load(HERE / "enemies_000.npz"))
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
act = tr["action"]
rows_out = []
for e in range(30):
    m = np.flatnonzero(tr["episode"] == e)
    r = res["episodes"][e]
    died1 = r["max_x"] < 330
    xs = tr["x_before"][m]
    # window: rows until x first exceeds 420 (or end)
    over = np.flatnonzero(xs > 420)
    end = over[0] if len(over) else len(m)
    w = m[:end]
    w = w[tr["x_before"][w] >= 120]
    if len(w) == 0:
        print(f"ep {e}: no rows in window (start x {xs[0]})")
        continue
    jumps = []
    for i in w:
        if z["jump_start"][i]:
            # A-hold run from this decision on
            k = i
            n = 0
            while k < m[-1] + 1 and tr["episode"][k] == e and HA[act[k]]:
                n += 1
                k += 1
            rnd = any(tr["random"][j] for j in range(i, min(k + 1, m[-1] + 1)))
            jumps.append((int(tr["x_before"][i]), int(tr["step"][i]), n, rnd, float(z["dx_prev"][i])))
    # landings: rows with on_ground True whose previous row was airborne
    land = []
    for i in w:
        if z["on_ground"][i] and i - 1 >= 0 and tr["episode"][i - 1] == e and z["airborne"][i - 1]:
            land.append((int(tr["x_before"][i]), int(tr["step"][i]), int(z["a_held_prev"][i]), int(z["mario_row_bottom"][i])))
    nrand = int(tr["random"][w].sum())
    rand_list = [(int(tr["step"][i]), int(tr["x_before"][i]), NAMES[act[i]]) for i in w if tr["random"][i]]
    print(f"ep {e:2d} start {r['start_steps']:2d} max_x {r['max_x']:4d} {r['end']:10s} {'DIED@G1' if died1 else '       '}"
          f" | jumps (x,step,Ahold,rand,v): {jumps} | landings (x,step,Aheld,feet): {land} | random: {rand_list}")
