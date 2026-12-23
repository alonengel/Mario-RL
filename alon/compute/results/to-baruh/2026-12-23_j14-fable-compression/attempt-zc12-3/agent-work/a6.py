import sys, numpy as np
sys.path.insert(0, "work")
from util import *
from track import *
call = int(sys.argv[1])
t = load(call)
S = np.load("work/S0.npy") if call == 0 else cameras(t)
P = np.load("work/P0.npy")
for it in range(2):
    S = refine_seq(t, S, P)
    P, cnt = build_pano(t, S)
np.save(f"work/S{call}.npy", S); np.save(f"work/P{call}.npy", P)
M, E = track_all(t, P, S)
np.save(f"work/M{call}.npy", M); np.save(f"work/E{call}.npy", E)
np.set_printoptions(linewidth=250, precision=1, suppress=True)
for ep in (0, 2):
    m = np.flatnonzero(t["episode"] == ep)
    print("episode", ep, "cols: step x S action random | row col score | enemy row col score")
    print(np.c_[t["step"][m], t["x_before"][m], S[m], t["action"][m], t["random"][m], M[m], E[m]][:66])
