"""Enemy tracks in the far level (calls 0, 2, 4; every game beyond x 1540), from the f05 residual detector (thr 18).
Classification of ground blobs (n >= 6 pixels, bottom row >= 70):
  Koopa  = top row <= 66 (24 px tall sprite: picture rows 65-72) and level x 1550-1760
  Goomba = top row >= 67 (16 px tall: rows 67/68-73)
Per decision: Mario x, camera, Koopa left..right and centre distance dK = Koopa centre - (x + 8), Goombas ahead
(centre distances dG). Per game: first sighting (camera, x of the enemy), speed (end-point difference per decision),
and the Koopa distance at each jump start. Output: out_f10_enemies.txt (summary) and far/enemy_tracks.npz.
Usage: python work/analysis/far/f10_enemies.py
"""
import numpy as np
from farlib import load, HERE, short, tag
from f05_objects import objects_in

out = open(HERE / "out_f10_enemies.txt", "w", encoding="utf-8")


def P(s=""):
    print(s)
    out.write(s + "\n")


rec = {k: [] for k in ("call", "ep", "step", "x", "cam", "koopa_x0", "koopa_x1", "g_centres")}
for call in (0, 2, 4):
    res, tr, z = load(call)
    for r in res["episodes"]:
        if r["max_x"] <= 1540:
            continue
        e = r["episode"]
        m = np.flatnonzero((tr["episode"] == e) & (tr["x_before"] >= 1540))
        m = m[m >= m[0]]
        P(f"=== call {call} game {e} (max x {r['max_x']}) ===")
        first_k = None
        first_g = None
        ktrack, gtrack = [], []
        for i in m:
            cam = int(z["camera_x"][i])
            xb = int(tr["x_before"][i])
            obs = objects_in(tr["picture"][i], cam, z, i, 18)
            kx = [(a, b) for a, b, r0, r1, n, sg in obs if r0 <= 66 and r1 >= 70 and n >= 6 and 1550 <= a <= 1760]
            gx = [0.5 * (a + b) for a, b, r0, r1, n, sg in obs if r0 >= 67 and r1 >= 70 and n >= 6 and a > 1740]
            k = kx[0] if kx else None
            if k is not None:
                ktrack.append((int(tr["step"][i]), k[0], k[1], cam, xb))
                if first_k is None:
                    first_k = (cam, k[0], k[1], xb)
            if gx:
                gtrack.append((int(tr["step"][i]), gx, cam, xb))
                if first_g is None:
                    first_g = (cam, gx, xb)
            rec["call"].append(call)
            rec["ep"].append(e)
            rec["step"].append(int(tr["step"][i]))
            rec["x"].append(xb)
            rec["cam"].append(cam)
            rec["koopa_x0"].append(k[0] if k else np.nan)
            rec["koopa_x1"].append(k[1] if k else np.nan)
            rec["g_centres"].append(";".join(f"{g:.0f}" for g in gx))
            dk = f"dK {0.5 * (k[0] + k[1]) - (xb + 8):+5.0f}" if k else "        "
            dg = " ".join(f"{g - (xb + 8):+5.0f}" for g in gx)
            P(f" s{tr['step'][i]:4d} x{xb:5d} cam {cam:5d} {short(tr['action'][i]):>3s}{'*' if tr['random'][i] else ' '} "
              f"ft{z['mario_row_bottom'][i]:3d} {tag(z, i)} {('K ' + f'{k[0]:.0f}-{k[1]:.0f}') if k else '         '} "
              f"{dk}  G {dg}")
        if first_k:
            P(f" Koopa first seen at camera {first_k[0]} (right edge {first_k[0] + 256}), x {first_k[1]:.0f}-{first_k[2]:.0f}, "
              f"Mario x {first_k[3]}")
        if len(ktrack) >= 2:
            (s0, a0, b0, c0, x0), (s1, a1, b1, c1, x1) = ktrack[0], ktrack[-1]
            if s1 > s0:
                P(f" Koopa speed (end points, left edge) {(a1 - a0) / (s1 - s0):+.2f} px/decision over {s1 - s0} decisions")
        if first_g:
            P(f" Goombas (x > 1740) first seen at camera {first_g[0]} (right edge {first_g[0] + 256}): centres "
              f"{', '.join(f'{g:.0f}' for g in first_g[1])}, Mario x {first_g[2]}")
        if len(gtrack) >= 2:
            (s0, g0, c0, x0), (s1, g1, c1, x1) = gtrack[0], gtrack[-1]
            if s1 > s0:
                P(f" Goomba-1 speed (end points) {(min(g1) - min(g0)) / (s1 - s0):+.2f} px/decision over {s1 - s0} decisions")
np.savez_compressed(HERE / "enemy_tracks.npz", **{k: np.asarray(v) for k, v in rec.items()})
out.close()
