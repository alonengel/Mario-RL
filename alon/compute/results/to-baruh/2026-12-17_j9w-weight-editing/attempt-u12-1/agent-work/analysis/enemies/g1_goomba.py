"""Where was the first Goomba? For every episode: the Goomba's level x (left edge, from the enemy table) when Mario
started the G1 take-off jump (passing) or when Mario landed with A held (dying), its speed, and where Mario and the
Goomba met. Usage: python work/analysis/enemies/g1_goomba.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, NAMES  # noqa: E402
from enemylib import load_objs, ground_enemies  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
o, by_row = load_objs()
xb = tr["x_before"]
speeds = []
for e in range(30):
    m = np.flatnonzero(tr["episode"] == e)
    died = res["episodes"][e]["max_x"] < 330
    track = []
    for i in m:
        if not (190 <= xb[i] <= 420):
            continue
        g = [(rel, j) for rel, j in ground_enemies(o, by_row, i, xb[i], lo=-60, hi=170) if 300 <= o["lx"][j] <= 360]
        if g:
            rel, j = min(g, key=lambda t: abs(t[0]))
            track.append((int(tr["step"][i]), int(xb[i]), float(o["lx"][j]), int(z["mario_row_bottom"][i])))
    if len(track) >= 3:
        st = np.array([t[0] for t in track], float)
        gx = np.array([t[2] for t in track])
        sp = (gx[-1] - gx[0]) / (st[-1] - st[0]) if st[-1] > st[0] else np.nan   # endpoint slope of the track (px/decision)
        speeds.append(sp)
    else:
        sp = np.nan
    # key moment: first jump start with x in 236..262 (passing) or the A-held landing in 240..280 (dying)
    key = None
    for i in m:
        if 236 <= xb[i] <= 262 and z["jump_start"][i]:
            key = ("take-off", i)
            break
    if key is None:
        for i in m:
            if 240 <= xb[i] <= 285 and z["on_ground"][i] and z["a_held_prev"][i] == 1:
                key = ("A-held landing", i)
                break
    ks = ""
    if key:
        i = key[1]
        g = [t for t in track if t[0] == tr["step"][i]]
        ks = f"{key[0]} at step {tr['step'][i]} x {xb[i]}: Goomba x {g[0][2]:.0f} (gap {g[0][2]-xb[i]:.0f} px)" if g else f"{key[0]} at step {tr['step'][i]} x {xb[i]}: Goomba not detected"
    first = track[0] if track else None
    last = track[-1] if track else None
    print(f"ep {e:2d} {'DIED' if died else 'pass'} | first seen: {('step %d Mario %d Goomba %.0f' % first[:3]) if first else '-'} | "
          f"last seen: {('step %d Mario %d Goomba %.0f feet %d' % last) if last else '-'} | track slope {sp:+.2f} px/dec | {ks}")
print("median Goomba track slope (px/decision):", np.nanmedian(speeds))
