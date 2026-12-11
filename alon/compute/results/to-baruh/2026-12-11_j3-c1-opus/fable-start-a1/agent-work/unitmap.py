"""python work/unitmap.py CALL UNIT EP:STEP ...  -> 7x7 map of (sum over channels of W7*feature) for the unit"""
import sys, numpy as np
sys.path.insert(0, "work")
from lib import load_call, stacks, conv_features
np.set_printoptions(linewidth=200, precision=2, suppress=True)
call, u = sys.argv[1], int(sys.argv[2])
t = load_call(call); w = dict(np.load("base.npz"))
W = w["7.weight"][u].reshape(64, 7, 7); b = w["7.bias"][u]
for spec in sys.argv[3:]:
    e, s = map(int, spec.split(":"))
    i = np.where((t["episode"] == e) & (t["step"] == s))[0][0]
    X, ok = stacks(t, [i])
    f = conv_features(w, X)[0].reshape(64, 7, 7)
    c = W*f
    print(f"ep{e} step{s} x{t['x_before'][i]} pre-act {c.sum()+b:+.2f} (trace hidden {t['hidden'][i][u]:.2f}) bias {b:+.3f}")
    print(c.sum(0))
    cc = c.reshape(64, -1); o = np.argsort(-np.abs(cc).max(1))[:6]
    flat = np.argsort(-np.abs(c.ravel()))[:10]
    print("  top terms (ch,row,col,val,feat):", [(int(k//49), int(k%49//7), int(k%7), round(float(c.ravel()[k]),2), round(float(f.ravel()[k]),2)) for k in flat])
