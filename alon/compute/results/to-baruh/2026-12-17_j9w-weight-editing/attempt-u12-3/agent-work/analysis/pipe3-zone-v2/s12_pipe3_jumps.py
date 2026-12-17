"""How do the games of call 001 (and 000) deal with pipe 3? For every game reaching x 640: each fresh A press made at
x 640-730 (first passage, before x first exceeds 740), with phase (G = real jump start, else air press), speed
(x gain over the 3 previous decisions / 3), hold length (consecutive A decisions), random flag; then whether pipe 3 was
passed (x > 740 later) and how many decisions were spent at the base (x 716-724, Qmax <= 10).
Also: pipe-2 base stalls (x 588-596 standing with Qmax <= 10) per game: length and how they ended."""
import numpy as np

from p3c import HAS_A, HERE, SHORT, load_trace

for call in (0, 1):
    t, res = load_trace(call)
    P = np.load(HERE / f"lab_{call:03d}.npz")
    ep, x, act, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
    print(f"\n######## call {call:03d}")
    for e in range(30):
        r = np.flatnonzero(ep == e)
        xs = x[r]
        if xs.max() < 640:
            continue
        passed = np.flatnonzero(xs > 740)
        end = passed[0] if len(passed) else len(r)
        out = []
        for p in range(1, end):
            i = r[p]
            if not (640 <= x[i] <= 730) or not HAS_A[act[i]] or HAS_A[act[r[p - 1]]]:
                continue
            hold = 0
            while p + hold < len(r) and HAS_A[act[r[p + hold]]]:
                hold += 1
            sp = (x[i] - x[r[max(0, p - 3)]]) / min(3, p)
            out.append(f"{x[i]}{'G' if P['phase'][i] == 0 else 'a'}{'*' if rnd[i] else ''}/v{sp:.0f}/h{hold}")
        base = int(((np.abs(xs[:end] - 720) <= 4) & (q[r[:end]].max(1) <= 10)).sum())
        p2 = int(((xs >= 588) & (xs <= 596) & (q[r].max(1) <= 10) & (P["phase"][r] == 0)).sum())
        res_e = res["episodes"][e]
        print(f"ep {e:2d} {'PASS' if len(passed) else 'fail'} max_x {res_e['max_x']:4d} {res_e['end']:4s} | pipe2-base stall {p2:3d} | pipe3 base rows {base:4d} | presses: " + " ".join(out))
