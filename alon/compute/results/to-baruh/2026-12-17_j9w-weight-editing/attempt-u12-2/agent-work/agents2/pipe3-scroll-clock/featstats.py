"""Statistics of conv features in pipe-face situations (traces 000-002 pooled), to understand how the 4-picture stack
encodes 'camera just stopped' (transition) versus 'fully static' versus 'scrolling'.
Groups (pipes 3 and 4 pooled, exact rows only):
  T0,T1,T2 = decisions 0,1,2 after arrival at a face; S = face, k>=3, scroll 0, Mario on the ground (h<6);
  RF = face, scroll 0, Mario rising/high (h>=8) (jump at the face); PR = run-up pass rise (h>=25);
  AP = approach, 2 decisions before arrival."""
import numpy as np

from common import ME, load_call

F, G = [], {}
lab = []
for c in (0, 1, 2):
    d = load_call(c)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    ex = d["exact"]
    face, k, pre, pr = g["face"], g["k"], g["pre"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    f34 = (face == 3) | (face == 4)
    lab_c = np.full(len(ex), "", object)
    lab_c[f34 & (k == 0)] = "T0"
    lab_c[f34 & (k == 1)] = "T1"
    lab_c[f34 & (k == 2)] = "T2"
    lab_c[f34 & (k >= 3) & (scr == 0) & (h < 6)] = "S"
    lab_c[f34 & (k >= 3) & (scr == 0) & (h >= 8)] = "RF"
    lab_c[((pr == 3) | (pr == 4)) & (h >= 25)] = "PR"
    lab_c[((pre == 3) | (pre == 4)) & (face == 0)] = "AP"
    lab_c[~ex] = ""
    m = lab_c != ""
    F.append(d["feat"][m])
    lab.append(lab_c[m])
F = np.concatenate(F)
lab = np.concatenate(lab)
names = ["T0", "T1", "T2", "S", "RF", "PR", "AP"]
for n in names:
    print(n, (lab == n).sum())
mu = {n: F[lab == n].mean(0) for n in names}
sd = {n: F[lab == n].std(0) for n in names}
np.savez(ME / "featstats.npz", **{f"mu_{n}": mu[n] for n in names}, **{f"sd_{n}": sd[n] for n in names})
# features that are high in early transition (T0,T1) and low when static (S, RF) and low in pass rises (PR)
tr = 0.5 * (mu["T0"] + mu["T1"])
lowref = np.maximum.reduce([mu["S"], mu["RF"], mu["PR"]])
spread = np.sqrt(0.5 * (sd["S"] ** 2 + sd["T1"] ** 2)) + 0.3
score = (tr - lowref) / spread
order = np.argsort(-score)[:25]
print("\nfeatures high in transition (T0,T1), low in static S / rise-at-face RF / pass-rise PR:")
print(" feat  ch r c |   T0    T1    T2     S    RF    PR    AP | sdS  sdT1")
for f in order:
    ch, rem = divmod(f, 49)
    r, cc = divmod(rem, 7)
    print(f"{f:5d} {ch:3d} {r} {cc} | " + " ".join(f"{mu[n][f]:5.2f}" for n in names) + f" | {sd['S'][f]:4.2f} {sd['T1'][f]:4.2f}")
# features high when static and low in transition (like S3's members)
score2 = (np.minimum(mu["S"], mu["RF"]) - np.maximum(mu["T0"], mu["T1"])) / (np.sqrt(0.5 * (sd["S"] ** 2 + sd["T1"] ** 2)) + 0.3)
order2 = np.argsort(-score2)[:25]
print("\nfeatures high when static (S and RF), low in early transition (T0,T1):")
print(" feat  ch r c |   T0    T1    T2     S    RF    PR    AP | sdS  sdT1")
for f in order2:
    ch, rem = divmod(f, 49)
    r, cc = divmod(rem, 7)
    print(f"{f:5d} {ch:3d} {r} {cc} | " + " ".join(f"{mu[n][f]:5.2f}" for n in names) + f" | {sd['S'][f]:4.2f} {sd['T1'][f]:4.2f}")
