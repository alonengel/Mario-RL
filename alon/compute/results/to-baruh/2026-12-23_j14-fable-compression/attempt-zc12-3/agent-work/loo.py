import sys, numpy as np, importlib
sys.path.insert(0, "work")
from route import *
mk = importlib.import_module(sys.argv[1])
S, C, X, EP = load_frames(mk.CALLS)
for e in [int(a) for a in sys.argv[2:]]:
    keep = EP != e
    w2, _ = mk.design(S[keep], C[keep], EP[keep])
    act, want, q, h2 = check(w2, mk.ZONES, mk.S_END, S[~keep], C[~keep], verbose=False)
    bad = np.flatnonzero(act != want)
    print(f"held-out episode {e}: frames {len(act)} wrong {len(bad)} at S={np.round(S[~keep][bad]).tolist()[:16]}")
