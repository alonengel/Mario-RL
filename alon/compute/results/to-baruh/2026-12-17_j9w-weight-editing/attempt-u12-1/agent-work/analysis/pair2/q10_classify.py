"""Master table of every post-pit-2 pair arrival (games with max x >= 1440), calls 0-5.
Columns: call/ep, network, outcome (PASS = max x > 1560), Mario's screen x (median at x 1400-1440; the camera lag),
pit-2 landing (first ground row at x >= 1420 after airborne rows: x, A held in the previous decision),
jump starts at x 1424-1489 ('early hops': x, action, * random, dc1), Left actions (recorded) at x 1440-1530 with
vertical state, blocked rows at x 1480-1495 (brick face), the first jump start at x >= 1486 (window: x, dc1, action),
and for every call the try4 greedy on the recorded approach: the first ground row with A released at x >= 1440 where
try4 would press A (x, dc1, pre122, a_pref), if it comes before the recorded take-off.
Output: out_q10_classify.txt"""
import numpy as np

from q00_lib import HERE, load, SH, HA, HL, apref, CALL_NET, CALLS

lines = []
hdr = ("call/ep | net | outcome | msx | pit-2 landing (x, A held) | early hops x1424-1489 | Left 1440-1530 | blocked 1480-1495 "
       "| window take-off (x>=1486) | try4 first A press on the recorded approach (ground, A released, x>=1440)")
lines.append(hdr)
for call in CALLS:
    d = load(call)
    q4 = d["Q4"].astype(np.float64)
    g4 = q4.argmax(1)
    ap = apref(q4)
    ft = d["s_mario_row_bottom"]
    asc = d["s_ascending"].astype(bool)
    gnd = d["s_on_ground"].astype(bool) | ((ft >= 70) & (ft <= 74) & ~asc)
    for ep in range(30):
        mx = d["res"]["episodes"][ep]["max_x"]
        if mx < 1440:
            continue
        m = np.flatnonzero((d["episode"] == ep) & (d["x_before"] >= 1380) & (d["x_before"] <= 1610))
        stretch = [m[0]]
        for k in m[1:]:
            if d["step"][k] == d["step"][stretch[-1]] + 1:
                stretch.append(k)
            else:
                break
        S = np.array(stretch)
        x = d["x_before"][S]
        msx = int(np.median(d["s_mario_screen_x"][S][(x >= 1400) & (x <= 1440)])) if ((x >= 1400) & (x <= 1440)).any() else -1
        land = None
        for j in range(1, len(S)):
            if x[j] >= 1420 and gnd[S[j]] and not gnd[S[j - 1]]:
                land = (int(x[j]), int(d["s_a_held_prev"][S[j]]))
                break
        hops, lefts, blk, win, t4 = [], [], [], None, None
        for k in S:
            xb = int(d["x_before"][k])
            js = bool(d["s_jump_start"][k])
            act = SH[d["action"][k]] + ("*" if d["random"][k] else "")
            dc = d["dc1"][k]
            dcs = "-" if np.isnan(dc) else f"{dc:.0f}"
            if js and 1424 <= xb <= 1489:
                hops.append(f"{xb} {act} dc{dcs}")
            if js and xb >= 1486 and win is None:
                win = f"{xb} dc{dcs} {act}"
            if HL[d["action"][k]] and 1440 <= xb <= 1530:
                st = "G" if gnd[k] else ("^" if asc[k] else "air")
                lefts.append(f"{xb}{act}{st}")
            if d["s_blocked"][k] and 1480 <= xb <= 1495:
                blk.append(xb)
            if t4 is None and xb >= 1440 and gnd[k] and d["s_a_held_prev"][k] == 0 and HA[g4[k]] and not d["random"][k]:
                t4 = f"{xb} dc{dcs} p122 {d['pre4'][k, 122]:.1f} aP {ap[k]:+.2f} ({SH[g4[k]]}; rec {act})"
        lines.append(f"c{call} e{ep:2d} | {CALL_NET[call]:5s} | {'PASS' if mx > 1560 else 'died'} {mx} | {msx} | {land} | "
                     f"{', '.join(hops) or '-'} | {' '.join(lefts) or '-'} | {blk or '-'} | {win or '-'} | {t4 or '-'}")
(HERE / "out_q10_classify.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
