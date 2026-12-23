"""Sharper camera alignment: a reference panorama (sharp) is extended by one 'leader' episode of a new call
(dead reckoning where the reference has no data), then every picture is matched to the reference on its own."""
import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from track import *
from proc import rule_step, cost_valid, pano_all

def refine_free(t, P, S0, span=8.0, step=0.25, minfrac=0.4, idx=None):
    S = S0.copy()
    offs = np.arange(-span, span + 1e-9, step)
    for i in (range(len(S)) if idx is None else idx):
        p = t["picture"][i].astype(np.float32)
        best, bo = np.inf, None
        for o in offs:
            if S0[i] + o < 0: continue
            c, frac = cost_valid(p, P, S0[i] + o)
            if frac >= minfrac and c < best - 1e-9: best, bo = c, o
        if bo is not None: S[i] = S0[i] + bo
    for ep in np.unique(t["episode"]):      # the camera never moves left
        m = np.flatnonzero(t["episode"] == ep)
        S[m] = np.maximum.accumulate(S[m])
    return S

def leader_track(t, ep, P, S_guess):
    """Camera of one episode: matched to P where P has data, dead reckoning (from Mario's x) beyond."""
    m = np.flatnonzero(t["episode"] == ep); xs = t["x_before"][m]
    S = np.zeros(len(m)); prev = None
    for k, i in enumerate(m):
        p = t["picture"][i].astype(np.float32)
        pred = S_guess[i] if prev is None else (rule_step(prev, xs[k - 1], xs[k]) if xs[k] > xs[k - 1] else prev)
        best, bs = np.inf, None
        for c in np.arange(max(pred - 6, 0 if prev is None else prev), pred + 6.01, 0.25):
            cst, frac = cost_valid(p, P, c)
            if frac >= 0.6 and cst < best: best, bs = cst, c
        prev = float(bs) if bs is not None else float(pred)
        S[k] = prev
    return m, S

if __name__ == "__main__":
    new = int(sys.argv[1]); leader = int(sys.argv[2]); old = [int(a) for a in sys.argv[3:]]
    ts_old = [load(c) for c in old]; Ss_old = [np.load(f"work/S{c}.npy") for c in old]
    Pref, cnt = pano_all(ts_old, Ss_old)
    t = load(new); S = np.load(f"work/S{new}.npy")
    m, Sl = leader_track(t, leader, Pref, S)
    S[m] = Sl
    # reference = old panorama + the leader's pictures where the old one has no data
    sub = {k: t[k][m] for k in ("picture", "x_before", "episode")}
    Pl, cl = build_pano(sub, Sl, width=Pref.shape[1])
    Pref2 = np.where(np.isnan(Pref), Pl, Pref)
    print("reference reaches", np.flatnonzero(~np.isnan(Pref2[40])).max())
    for it in range(2):
        S = refine_free(t, Pref2, S)
        S[m] = Sl
    np.save(f"work/S{new}.npy", S)
    P, cnt = pano_all(ts_old + [t], Ss_old + [S])
    np.save("work/P_all.npy", P)
    # consistency test at pipe 4
    mm = np.flatnonzero(t["x_before"] == 898); vals = []
    for i in mm[::7]:
        row = t["picture"][i][60].astype(int); j = np.flatnonzero(row[25:70] > 150)
        if len(j): vals.append(S[i] + (25 + j[0]) * SC)
    print("pipe-4 edge world position: mean %.1f std %.2f n %d" % (np.mean(vals), np.std(vals), len(vals)))
    M, E = track_all(t, P, S)
    np.save(f"work/M{new}.npy", M); np.save(f"work/E{new}.npy", E)
