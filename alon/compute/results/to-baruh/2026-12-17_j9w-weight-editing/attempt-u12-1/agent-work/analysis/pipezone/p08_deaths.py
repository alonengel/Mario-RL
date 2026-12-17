"""Deaths in an x window: the last N decisions of each game (compact), plus a picture sheet (one row per game,
last K newest pictures cropped around Mario) in img/NAME.png.
Usage: python p08_deaths.py CALL XLO XHI N K NAME"""
import sys
import numpy as np
from pzc import load, montage, write_png, SHORT, HERE, HOLDS_A

call, xlo, xhi, N, K, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
res, tr, z = load(call)
o = dict(np.load(HERE / f"objs_{call:03d}.npz"))
L, R, r0, r1 = 16, 24, 34, 78
sheet = []
eps = [r["episode"] for r in res["episodes"] if xlo <= r["max_x"] <= xhi and r["end"] == "died"]
for e in eps:
    m = np.flatnonzero(tr["episode"] == e)
    r = res["episodes"][e]
    print(f"ep {e:2d} max {r['max_x']} len {r['length']}")
    for i in m[-N:]:
        kk = np.flatnonzero(o["row"] == i)
        objs = " ".join(f"[{o['lx'][j]-tr['x_before'][i]:+.0f} r{o['top'][j]}-{o['bottom'][j]}]" for j in kk
                        if o["bottom"][j] >= 60 and o["npx"][j] >= 4 and abs(o['lx'][j]-tr['x_before'][i]) < 120)
        st = 'G' if z['on_ground'][i] else ('^' if z['ascending'][i] else ('v' if z['descending'][i] else '-'))
        print(f"   {tr['step'][i]:4d} x {tr['x_before'][i]:4d} row {z['mario_row_bottom'][i]:3d}{st} ar {z['a_run'][i]:2d} "
              f"{SHORT[tr['action'][i]]:3s}{'*' if tr['random'][i] else ' '} aP {z['a_pref'][i]:+6.2f} q {z['qmax'][i]:6.1f} | {objs}")
    row = []
    for i in m[-K:]:
        c = int(round(z["mario_col_pred"][i]))
        pic = tr["picture"][i]
        im = np.zeros((r1 - r0, L + R), np.uint8)
        for j in range(L + R):
            cc = c - L + j
            if 0 <= cc < 84:
                im[:, j] = pic[r0:r1, cc]
        if tr["random"][i]:
            im[0, :] = 255
        if HOLDS_A[tr["action"][i]]:
            im[-2:, :6] = 0
        row.append(im)
    while len(row) < K:
        row.insert(0, np.full((r1 - r0, L + R), 255, np.uint8))
    sheet.extend(row)
write_png(HERE / "img" / f"{name}.png", montage(sheet, cols=K, scale=4, fill=255))
print("episodes (rows of the sheet):", eps)
