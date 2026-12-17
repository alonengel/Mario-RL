"""Every arrival at the post-pit-2 Goomba pair (games whose max x >= 1440), calls 0-5, decision by decision.
Columns: step, x, dx, feet row, vertical state (G ground, ^ rising, v falling, - apex, ? not found), J = jump start,
Ap = A held in the previous decision, blk = blocked (Right held and x did not grow), recorded action (* = random),
recorded-network greedy, try4 greedy, try4 a_pref, try4 left lead (best Left - best non-Left), try4 gaps
Q[g4]-Q[A] and Q[g4]-Q[RB], pre-activations of 122 (Goomba ahead), 447, 429, 228, 421, 486, and the detected Goomba
distances dc (centre - (x + 8)).
Writes out_q02_arrivals_CALL.txt and a compact per-arrival summary (out_q02_summary.txt).
Usage: python work/analysis/pair2/q02_arrivals.py [CALL ...]"""
import sys

import numpy as np

from q00_lib import HERE, load, SH, HA, HL, apref, llead, vstate, CALLS

calls = [int(a) for a in sys.argv[1:]] or list(CALLS)
UN = (122, 447, 429, 228, 421, 486)
summ = []
for call in calls:
    d = load(call)
    tr = d["tr"]
    q4 = d["Q4"].astype(np.float64)
    g4 = q4.argmax(1)
    grec = d["Qrec"].argmax(1)
    ap = apref(q4)
    ll = llead(q4)
    pre = d["pre4"]
    lines = []
    for ep in range(30):
        mx = d["res"]["episodes"][ep]["max_x"]
        if mx < 1440:
            continue
        m = np.flatnonzero((d["episode"] == ep) & (d["x_before"] >= 1380) & (d["x_before"] <= 1610))
        if not len(m):
            continue
        # first contiguous stretch of decisions
        stretch = [m[0]]
        for k in m[1:]:
            if d["step"][k] == d["step"][stretch[-1]] + 1:
                stretch.append(k)
            else:
                break
        end = d["res"]["episodes"][ep]["end"]
        lines.append(f"\n=== call {call} ep {ep}: max x {mx} ({end}); start steps {d['res']['episodes'][ep]['start_steps']}")
        lines.append("  step     x  dx ft st J Ap blk   rec  grec   g4  aP4   LL4  gapA  gapRB |  p122  p447  p429  p228  p421  p486 | dc")
        land = None
        hops, lefts, js_first = [], [], None
        prev_air = False
        for i in stretch:
            xb = int(d["x_before"][i])
            st = vstate(d, i)
            js = bool(d["s_jump_start"][i])
            if land is None and xb >= 1424 and st == "G" and prev_air:
                land = (int(d["step"][i]), xb, int(d["s_a_held_prev"][i]))
            prev_air = st != "G"
            if js and xb >= 1424:
                dcv = d["dc1"][i]
                hops.append((int(d["step"][i]), xb, SH[d["action"][i]] + ("*" if d["random"][i] else ""),
                             None if np.isnan(dcv) else round(float(dcv))))
            if HL[d["action"][i]] and 1440 <= xb <= 1530:
                lefts.append((int(d["step"][i]), xb, SH[d["action"][i]] + ("*" if d["random"][i] else ""), st))
            dcs = [v for v in (d["dc1"][i], d["dc2"][i], d["dc3"][i]) if np.isfinite(v)]
            blk = bool(d["s_blocked"][i])
            dx = d["s_dx"][i]
            lines.append(
                f"  s{d['step'][i]:3d} {xb:5d} {dx:3.0f} {d['s_mario_row_bottom'][i]:2d} {st:>2s} {'J' if js else ' '} "
                f"{d['s_a_held_prev'][i]:2d} {'B' if blk else ' '}  {SH[d['action'][i]]:>4s}{'*' if d['random'][i] else ' '}"
                f"{SH[grec[i]]:>4s} {SH[g4[i]]:>4s} {ap[i]:+5.2f} {ll[i]:+5.2f} {q4[i, g4[i]] - q4[i, 5]:5.2f} "
                f"{q4[i, g4[i]] - q4[i, 3]:6.2f} | " + " ".join(f"{pre[i, u]:5.1f}" for u in UN) + " | "
                + " ".join(f"{v:+.0f}" for v in dcs))
        summ.append((call, ep, mx, end, land, hops, lefts))
    (HERE / f"out_q02_arrivals_{call}.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"call {call}: {sum(1 for s in summ if s[0] == call)} arrivals written")
with open(HERE / "out_q02_summary.txt", "w", encoding="utf-8") as f:
    for call, ep, mx, end, land, hops, lefts in summ:
        f.write(f"c{call} e{ep:2d} max {mx:4d} {'PASS' if mx > 1560 else 'died'} | landing (step, x, A held) {land} | "
                f"jump starts x>=1424: {hops} | Left at 1440-1530: {lefts}\n")
print((HERE / "out_q02_summary.txt").read_text(encoding="utf-8"))
