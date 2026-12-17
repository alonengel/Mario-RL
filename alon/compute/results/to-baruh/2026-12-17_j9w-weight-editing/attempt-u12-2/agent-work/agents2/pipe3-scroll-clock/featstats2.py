"""Which conv features separate 'low near the face, still scrolling' (AP, T0) from 'run-up pass rise' (PR)?
Also print z349 distributions per group (pipes 3/4 pooled; and per pipe)."""
import numpy as np

from common import ME, load_call, load_w, CUR

w = load_w(CUR)
F, lab, Z, P, H, X = [], [], [], [], [], []
for c in (0, 1, 2):
    d = load_call(c)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    ex = d["exact"]
    face, k, pre, pr = g["face"], g["k"], g["pre"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    lab_c = np.full(len(ex), "", object)
    pipe = np.zeros(len(ex), int)
    for p in (3, 4):
        lab_c[(face == p) & (k == 0)] = "T0"
        lab_c[(face == p) & (k == 1)] = "T1"
        lab_c[(face == p) & (k >= 3) & (scr == 0) & (h < 6)] = "S"
        lab_c[(pr == p) & (h >= 25)] = "PR"
        lab_c[(pr == p) & (h < 25)] = "PRlow"
        lab_c[(pre == p) & (face == 0)] = "AP"
        pipe[(face == p) | (pr == p) | (pre == p)] = p
    lab_c[~ex] = ""
    m = lab_c != ""
    F.append(d["feat"][m])
    lab.append(lab_c[m])
    Z.append(T["zc"][m, 349])
    P.append(pipe[m])
    H.append(h[m])
    X.append(d["x_before"][m])
F = np.concatenate(F)
lab = np.concatenate(lab)
Z = np.concatenate(Z)
P = np.concatenate(P)
H = np.concatenate(H)
X = np.concatenate(X)
for p in (3, 4):
    for n in ("AP", "T0", "T1", "S", "PR", "PRlow"):
        m = (lab == n) & (P == p)
        if m.sum():
            print(f"pipe {p} {n:5s} n={m.sum():4d} z349 min {Z[m].min():6.1f} p10 {np.percentile(Z[m], 10):6.1f} "
                  f"med {np.median(Z[m]):6.1f} p90 {np.percentile(Z[m], 90):6.1f} max {Z[m].max():6.1f}")
# PR detail: x, height, z349
print("\nPR states (pass rises): x, height, z349 sorted by z349 (top 25)")
m = np.flatnonzero(lab == "PR")
for i in m[np.argsort(-Z[m])][:25]:
    print(f"  pipe {P[i]} x {X[i]} h {H[i]:5.0f} z349 {Z[i]:6.1f}")
print("\nAP states: x, height, z349 sorted ascending (lowest 25)")
m = np.flatnonzero(lab == "AP")
for i in m[np.argsort(Z[m])][:25]:
    print(f"  pipe {P[i]} x {X[i]} h {H[i]:5.0f} z349 {Z[i]:6.1f}")
