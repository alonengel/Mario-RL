"""'Release once, then press' windows at the 5 Koopa F2 deaths (step-4 mechanism, on the recorded observations).
For the A-held landing (LAND) and the next 3 decisions: try4 greedy, a_pref (best A - best non-A), RB_need (Q[greedy] - Q[R+B]),
h122 and its step-3 A vote (0.6 * h122), dK.
A capped push that releases at LAND and lets the network press at LAND+1 needs, independent of which unit carries it:
  R+B form : RB_need(LAND) < P < Q[best A](LAND+1) - Q[R+B](LAND+1)
  veto form: a_pref(LAND) < V < a_pref(LAND+1)          (V subtracted from all five A actions)
Usage: python work/analysis/koopa/ko20_windows.py > work/analysis/koopa/out_ko20_windows.txt
"""
import numpy as np
from kolib import load, cache, short

G = [(2, 21, 218), (4, 4, 198), (4, 24, 342), (5, 4, 209), (5, 10, 219)]
A = [2, 4, 5, 7, 9]
N = [0, 1, 3, 6, 8, 10, 11]
T = dict(np.load(__import__("kolib").HERE / "tracks.npz"))
tk = {(int(c), int(r)): k for k, (c, r) in enumerate(zip(T["call"], T["row"]))}
for call, e, s in G:
    res, tr, z = load(call)
    c = cache(call)
    pos = {r: k for k, r in enumerate(c["rows"])}
    print(f"=== c{call} e{e}: A-held landing s{s}")
    vals = []
    for d in range(4):
        m = np.flatnonzero((tr["episode"] == e) & (tr["step"] == s + d))
        if not len(m) or m[0] not in pos:
            continue
        i = m[0]
        k = pos[i]
        q = c["q4"][k].astype(np.float64)
        h122 = max(0.0, float(c["pre"][k, 122]))
        g = int(q.argmax())
        ap = q[A].max() - q[N].max()
        rbn = q[g] - q[3]
        arb = q[A].max() - q[3]
        kk = tk.get((call, int(i)))
        dK = T["dK"][kk] if kk is not None else np.nan
        vals.append((ap, rbn, arb))
        print(f"   s{s + d} x{tr['x_before'][i]} ft{z['mario_row_bottom'][i]} Ah{z['a_held_prev'][i]:+d} dK {dK:+4.0f} "
              f"try4 {short(g):>3s} a_pref {ap:+6.2f} RB_need {rbn:6.2f} (bestA - RB {arb:+6.2f}) h122 {h122:5.1f} "
              f"(A vote {0.6 * h122:4.1f})")
    if len(vals) >= 2:
        (ap0, rb0, _), (ap1, rb1, arb1) = vals[0], vals[1]
        w1 = f"{rb0:.2f} < P < {arb1:.2f}" + ("  (EMPTY)" if rb0 >= arb1 else f"  (width {arb1 - rb0:.2f})")
        w2 = f"{ap0:.2f} < V < {ap1:.2f}" + ("  (EMPTY)" if ap0 >= ap1 else f"  (width {ap1 - ap0:.2f})")
        print(f"   window R+B form: {w1}; veto form: {w2}")
