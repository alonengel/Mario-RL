"""Mario's screen x (state table: x_before - camera_x) along each pair arrival, from x 1150 to the pair, calls 0-5.
Purpose: find what sets Mario's screen position at the pair (the camera lag), because unit 122 responds to the
Goomba's SCREEN position (out_q03_screen122.txt).
Per arrival: one line per decision with x, dx, msx, scroll, feet row, state, action (recorded), plus the msx at the
first ground decision with x >= 1480 and the outcome. Output: out_q05_msx.txt"""
import numpy as np

from q00_lib import HERE, load, SH, vstate, CALLS

lines = []
summ = []
for call in CALLS:
    d = load(call)
    z = d["z_all"]
    tr = d["tr"]
    for ep in range(30):
        mx = d["res"]["episodes"][ep]["max_x"]
        if mx < 1440:
            continue
        idx = np.flatnonzero((tr["episode"] == ep) & (tr["x_before"] >= 1150) & (tr["x_before"] <= 1530))
        if not len(idx):
            continue
        lines.append(f"\n=== c{call} e{ep} max {mx}")
        seq = []
        for i in idx:
            msx = int(z["mario_screen_x"][i])
            seq.append(f"{tr['x_before'][i]}:{msx}:{SH[tr['action'][i]]}{'*' if tr['random'][i] else ''}"
                       f":{z['mario_row_bottom'][i]}")
        for j in range(0, len(seq), 10):
            lines.append("  " + "  ".join(seq[j:j + 10]))
        # msx at the first ground decision at x >= 1480
        g = [i for i in idx if tr["x_before"][i] >= 1480 and z["on_ground"][i]]
        m14 = [i for i in idx if 1400 <= tr["x_before"][i] <= 1440]
        m12 = [i for i in idx if 1200 <= tr["x_before"][i] <= 1300]
        summ.append((call, ep, mx, int(z["mario_screen_x"][g[0]]) if g else None,
                     int(np.median(z["mario_screen_x"][m14])) if m14 else None,
                     int(np.median(z["mario_screen_x"][m12])) if m12 else None))
lines.append("\nsummary: call ep max_x | msx at first ground row x>=1480 | median msx x 1400-1440 | median msx x 1200-1300")
for s in summ:
    lines.append(f"  c{s[0]} e{s[1]:2d} {s[2]:4d} {'PASS' if s[2] > 1560 else 'died'} | {s[3]} | {s[4]} | {s[5]}")
(HERE / "out_q05_msx.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[-(len(summ) + 1):]))
