"""Koopa and Goomba tracks for every row with x_before >= 1500 of every far game (max x > 1540) of calls 0-5.
Detectors: far/f05_objects.py residual blobs against the far panorama (Koopa = ground blob with top row <= 66 at level
x 1550-1760; Goomba blobs = top row >= 67, x > 1740) and pairs/goomba.py (bright body + dark feet, x > 1700).
dK = Koopa centre - (Mario x + 8). dG = Goomba centre - (Mario x + 8) (nearest ahead, f05 first, else goomba.py).
Output: work/analysis/koopa/tracks.npz (row, call, ep, step, x, koopa_c, dK, dG1, dG2) and a per-game summary
(first sighting, speed) to stdout.
Usage: python work/analysis/koopa/ko04_tracks.py > work/analysis/koopa/out_ko04_tracks.txt
"""
import numpy as np
from kolib import load, koopa_goombas, HERE

rec = {k: [] for k in ("row", "call", "ep", "step", "x", "koopa_c", "dK", "dG1", "dG2", "cam")}
for call in (0, 2, 4, 5):
    res, tr, z = load(call)
    for r in res["episodes"]:
        if r["max_x"] <= 1540:
            continue
        e = r["episode"]
        m = np.flatnonzero((tr["episode"] == e) & (tr["x_before"] >= 1500))
        m = np.arange(m[0], np.flatnonzero(tr["episode"] == e)[-1] + 1)
        ks = []
        for i in m:
            xb = int(tr["x_before"][i])
            kp, blobs, gs = koopa_goombas(tr, z, i)
            kc = 0.5 * (kp[0] + kp[1]) if kp else np.nan
            g = sorted(blobs) if blobs else sorted(gs)
            ahead = [v - xb - 8 for v in g if v - xb - 8 > -16]
            rec["row"].append(i)
            rec["call"].append(call)
            rec["ep"].append(e)
            rec["step"].append(int(tr["step"][i]))
            rec["x"].append(xb)
            rec["cam"].append(int(z["camera_x"][i]))
            rec["koopa_c"].append(kc)
            rec["dK"].append(kc - xb - 8 if kp else np.nan)
            rec["dG1"].append(ahead[0] if len(ahead) > 0 else np.nan)
            rec["dG2"].append(ahead[1] if len(ahead) > 1 else np.nan)
            if kp:
                ks.append((int(tr["step"][i]), kc, int(z["camera_x"][i]), xb))
        if ks:
            s0, k0, c0, x0 = ks[0]
            s1, k1, c1, x1 = ks[-1]
            sp = (k1 - k0) / (s1 - s0) if s1 > s0 else np.nan
            print(f"call {call} game {e:2d} (max x {r['max_x']}): Koopa first seen s{s0} at camera {c0} (Mario x {x0}), "
                  f"centre {k0:.0f}; last s{s1} centre {k1:.0f}; speed {sp:+.2f} px/decision")
        else:
            print(f"call {call} game {e:2d} (max x {r['max_x']}): no Koopa seen")
np.savez_compressed(HERE / "tracks.npz", **{k: np.asarray(v) for k, v in rec.items()})
print("rows", len(rec["row"]))
