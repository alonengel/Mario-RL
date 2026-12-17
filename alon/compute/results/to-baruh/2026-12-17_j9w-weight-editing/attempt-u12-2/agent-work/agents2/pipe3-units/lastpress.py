"""For every first ground contact in the gap/face (call 2 + unique call 0), the last A press edge before it:
x, height, decisions before landing, random or not; and the last release before that press."""
import numpy as np

from common import HAS_A, ME, SHORT, load_call

rows = np.load(ME / "final_table.npy", allow_pickle=True)
for c in (0, 2):
    d = load_call(c, feat=False)
    tr = np.load(ME / f"track{c:03d}.npz")
    ap = np.load(ME / "approaches.npy", allow_pickle=True)
    for r in rows:
        if r[0] != c or r[6] < 0:
            continue
        e = r[1]
        o = [a for a in ap if a["call"] == c and a["ep"] == e][0]
        m = np.flatnonzero(d["episode"] == e)
        st, x, a, rnd = d["step"][m], d["x_before"][m].astype(int), d["action"][m], d["random"][m]
        h = tr["height"][m]
        k1 = int(np.flatnonzero(st == o["L1_step"])[0])
        A = HAS_A[a]
        pA = np.r_[False, A[:-1]]
        presses = [k for k in range(k1) if A[k] and not pA[k]]
        rels = [k for k in range(k1) if pA[k] and not A[k]]
        kp = presses[-1] if presses else None
        kr = max([k for k in rels if kp is None or k < kp] or [-1])
        held = pA[k1]
        txt = (f"last press s{st[kp]} x{x[kp]} h{h[kp]:5.1f} {SHORT[a[kp]]}{'*' if rnd[kp] else ''} "
               f"{k1 - kp} dec before landing" if kp is not None else "no press")
        rtxt = f"; release before it s{st[kr]} x{x[kr]} h{h[kr]:5.1f}" if kr >= 0 else ""
        print(f"c{c} ep{e:2d} land x{x[k1]} A {'held' if held else 'free'} | {txt}{rtxt} | {r[12]}")
