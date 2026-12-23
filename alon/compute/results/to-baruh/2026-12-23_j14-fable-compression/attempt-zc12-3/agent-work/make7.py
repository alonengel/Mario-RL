# Trial 7: pipe 2 by a standing jump.  Mario runs into the pipe ("no A"), a tight landmark of the *standing still at
# the foot* screen presses A, he lands on top of the pipe, and a new press there carries him to the top of pipe 3.
import sys, numpy as np
sys.path.insert(0, "work")
from route import *
from util import *
import make3
from make3 import dither_unit2, DITHER
CALLS_B = [1, 2, 3, 4, 5, 6]
JOIN = 1292
ZONES_A = [(0, 54), (142, 224), (274, 292), (314, 352),
           (506, 652),       # on top of pipe 2: jump to the top of pipe 3 (A stays held; he then walks off pipe 3)
           (762, 822), (916, 1028), (1204, 1292)]
ZONES_B = [(1204, 1292), (1374, 1458), (1494, 1580), (1617, 1716), (1765, 1850),
           (2059, 2125),     # top of staircase 1 and its gap (same screens as the top of pipe 2 and behind it)
           (2302, 2358)]     # top of staircase 2 (same screens as the foot of pipe 4)
S_END = 2358
ZONES = ZONES_A[:-1] + ZONES_B
RADIUS = make3.RADIUS
QB, OFFSET, QB_RADIUS = (1617, 1716), 771, 1.8
WEAK_FROM, WEAK = 1990, 0.3
FOOT = dict(x=(593, 597), cam=(481, 490), piece=3.0, radius=0.45, peak=5.0)    # standing at the foot of pipe 2

def all_frames(calls):
    out = dict(S=[], C=[], X=[], EP=[], ST=[])
    for call in calls:
        t = load(call); s = np.load(f"work/S{call}.npy"); x = t["x_before"]; ep = t["episode"]
        st = np.zeros(len(x), int)
        for i in range(1, len(x)):
            if ep[i] == ep[i - 1] and s[i] == s[i - 1]: st[i] = st[i - 1] + 1     # decisions since the camera last moved
        out["S"].append(s); out["C"].append(t["hidden"][:, :32].astype(np.float64)); out["X"].append(x)
        out["EP"].append(ep + 1000 * call); out["ST"].append(st)
    return {k: np.concatenate(v) for k, v in out.items()}

def foot_landmarks(F):
    m = (F["X"] >= FOOT["x"][0]) & (F["X"] <= FOOT["x"][1]) & (F["ST"] >= 2)
    lms = []
    for lo in np.arange(FOOT["cam"][0], FOOT["cam"][1], FOOT["piece"]):
        k = m & (F["S"] >= lo) & (F["S"] < lo + FOOT["piece"])
        if k.sum() < 3: continue
        g = np.mean([F["C"][k & (F["EP"] == e)].mean(0) for e in np.unique(F["EP"][k])], axis=0)
        lms.append(dict(g=g, R2=FOOT["radius"] ** 2, act=4, gain=FOOT["peak"] / FOOT["radius"] ** 2, lo=lo, hi=lo + FOOT["piece"], lab="A", n=int(k.sum()), foot=True))
    return lms

def design(F):
    S3, C3, X3, EP3 = load_frames(make3.CALLS)
    _, lms3 = make3.design(S3, C3, EP3)
    A = [dict(l) for l in lms3 if l["hi"] <= JOIN + 0.01]
    for l in A:
        lab = "A" if any(a <= 0.5 * (l["lo"] + l["hi"]) < b for a, b in ZONES_A) else "n"
        l["lab"] = lab; l["act"] = 4 if lab == "A" else 3
        l.pop("boost", None)
        if l["lo"] >= 274 and l["hi"] <= 292: l["boost"] = 1.5
    mB = np.isin(F["EP"] // 1000, CALLS_B)
    SB, CB, EPB = F["S"][mB], F["C"][mB], F["EP"][mB]
    B = [l for l in make_landmarks(ZONES_B, S_END, SB, CB, EPB) if l["lo"] >= JOIN - 0.01]
    ds = []
    for a in (846, 858, 870, 882):
        P = CB[(SB >= a) & (SB < a + 12)]; Q = CB[(SB >= a + OFFSET) & (SB < a + OFFSET + 12)]
        d = Q.mean(0) - P.mean(0); ds.append(d / np.linalg.norm(d))
    u = np.mean(ds, 0); u /= np.linalg.norm(u)
    for l in B:
        if l["lo"] >= QB[0] and l["hi"] <= QB[1]:
            m = (SB >= l["lo"]) & (SB < l["hi"]); ref = CB[(SB >= l["lo"] - OFFSET) & (SB < l["hi"] - OFFSET)]
            if len(ref) and m.sum():
                dark = ((CB[m] - ref.mean(0)) @ u) > 1.2
                if dark.sum() >= 2: l["g"] = CB[m][dark].mean(0); l["n"] = int(dark.sum()); l["dark"] = True
    lms = set_radii(A + B, factor=RADIUS[0], rmin=RADIUS[1], rmax=RADIUS[2])
    for l in lms:
        if l.get("dark"):
            l["gain"] *= l["R2"] / QB_RADIUS ** 2; l["R2"] = QB_RADIUS ** 2
        if l["lo"] >= WEAK_FROM: l["gain"] *= WEAK
    lms = lms + foot_landmarks(F)
    w = build(lms, dither=None)
    dither_unit2(w, 255, DITHER["dims"], DITHER["signs"], DITHER["tau"])
    w["5.weight"][3, 255] = DITHER["gain"]; w["5.bias"][4] = 0.05
    return {k: v.astype(np.float32) for k, v in w.items()}, lms

if __name__ == "__main__":
    F = all_frames([0, 1, 2, 3, 4, 5, 6])
    w, lms = design(F)
    print("landmarks", len(lms), " foot landmarks:", [(l["lo"], l["n"]) for l in lms if l.get("foot")])
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "work/try7.npz", **w)
    q, h2 = mlp(w, F["C"]); act = q.argmax(1)
    S, X, ST, EP = F["S"], F["X"], F["ST"], F["EP"]
    # (1) approach: moving pictures before the stop must be "no A"
    mv = (S >= 440) & (S < 500) & (X < 593) & (ST == 0)
    g = np.unique(EP[mv]); bad = [e for e in g if (act[mv & (EP == e)] == 4).any()]
    print(f"approach to pipe 2 (moving, x < 593): pictures with A {(act[mv] == 4).sum()} of {mv.sum()}; games {len(bad)} of {len(g)}")
    # (2) at the stop: A after how many decisions
    for k in (0, 1, 2, 3, 5, 8):
        f = (X >= 593) & (X <= 595) & (ST == k) & (S >= 470) & (S < 497)
        print(f"   standing at the foot, camera still for {k} decisions: A in {(act[f] == 4).sum()} of {f.sum()}")
    # (3) rising in a standing jump at the foot: pictures at x 594..600 with the camera still, taken from games; and on top
    f = (X >= 598) & (X <= 640) & (S >= 485) & (S < 506)
    print("   camera 485..506 while over/on the pipe (x 598..640): A in", (act[f] == 4).sum(), "of", f.sum())
    f = (S >= 506) & (S < 650)
    print("   camera 506..650: A in", (act[f] == 4).sum(), "of", f.sum())
    t = load(3); S3 = np.load("work/S3.npy"); C = t["hidden"][:, :32].astype(np.float64)
    q3, _ = mlp(w, C); d = q3.argmax(1) != t["q"].argmax(1)
    print("differences to step 3 on its own pictures at the edges:", {e: int((d & (S3 >= e - 10) & (S3 < e + 10)).sum()) for e in (142, 274, 292, 762, 916, 1204)})
