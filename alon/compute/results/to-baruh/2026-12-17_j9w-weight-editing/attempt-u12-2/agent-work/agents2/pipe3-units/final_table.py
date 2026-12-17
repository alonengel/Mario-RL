"""Final per-approach table for pipe 3 (unique approaches of calls 000-002, i.e. call-0 approaches whose action prefix
up to the first gap landing is not repeated in a later call). Uses approaches.npy (approach_table.py) and classes.
Columns: launch | last release before L1 (x,h) | presses in the air during the final descent (x,h) | L1 x, A state |
first gap jump: x, delay, A-hold length | RISE1 action and margin dA (current net) | outcome."""
import numpy as np

from common import HAS_A, ME, NETS, SHORT, load_call, load_net, pre, qfrom

rows = np.load(ME / "approaches.npy", allow_pickle=True)
w2 = load_net(NETS[2])
D = {c: load_call(c) for c in (0, 1, 2)}
TR = {c: np.load(ME / f"track{c:03d}.npz") for c in (0, 1, 2)}
CL = {c: np.load(ME / f"classes{c:03d}.npz") for c in (0, 1, 2)}
out = []
for o in rows:
    c, e = o["call"], o["ep"]
    d, tr, cl = D[c], TR[c], CL[c]
    m = np.flatnonzero(d["episode"] == e)
    st, x, a, rnd = d["step"][m], d["x_before"][m].astype(int), d["action"][m], d["random"][m]
    h = tr["height"][m]
    if o["L1_x"] < 0:
        k1 = None
    else:
        k1 = int(np.flatnonzero(st == o["L1_step"])[0])
    # duplicate check at the landing (or at x>=641) decision
    kref = k1 if k1 is not None else int(np.flatnonzero(x >= 641)[0])
    if cl["dup"][m[kref]]:
        continue
    A = HAS_A[a]
    pA = np.r_[False, A[:-1]]
    # final descent: from the last decision with rising height before L1 (apex) to L1
    rel_s, press_s = [], []
    if k1 is not None:
        kk = k1 - 1
        while kk > 0 and np.isfinite(h[kk]) and np.isfinite(h[kk - 1]) and h[kk - 1] >= h[kk] - 3 and x[kk] >= 600:
            kk -= 1
        for j in range(kk, k1):
            if A[j] and not pA[j]:
                press_s.append(f"{x[j]}/{h[j]:.0f}{'*' if rnd[j] else ''}")
            if pA[j] and not A[j]:
                rel_s.append(f"{x[j]}/{h[j]:.0f}{'*' if rnd[j] else ''}")
    r1 = ""
    if o["J_x"] > 0:
        kj = int(np.flatnonzero(st == o["J_step"])[0])
        if kj + 1 < len(m):
            i = m[kj + 1]
            q = qfrom(w2, pre(w2, d["feat"][i:i + 1]))[0]
            dA = q[HAS_A].max() - q[~HAS_A].max()
            r1 = f"{SHORT[a[kj + 1]]}{'*' if rnd[kj + 1] else ''}({dA:+.2f})"
    res = "PASS" if o["passed"] else f"fail{o['maxx']}"
    out.append((c, e, o["launch_s"], o["launch_x"], ",".join(rel_s), ",".join(press_s), o["L1_x"],
                ("held" if o["A_at_L1"] else "free") if o["L1_x"] > 0 else "-", o["J_x"], o["J_delay"], o["J_hold"],
                r1, res))
print("c ep launch     | releases in descent | presses in air (x/h) | L1   A    | jump x dly hold | RISE1      | result")
for r in out:
    print(f"{r[0]} {r[1]:2d} {r[2]:6s}{r[3]:4d} | {r[4]:19s} | {r[5]:20s} | {r[6]:4d} {r[7]:4s} | {r[8]:4d} {r[9]:3d} {r[10]:4d} "
          f"| {r[11]:10s} | {r[12]}")
np.save(ME / "final_table.npy", np.array(out, dtype=object), allow_pickle=True)
