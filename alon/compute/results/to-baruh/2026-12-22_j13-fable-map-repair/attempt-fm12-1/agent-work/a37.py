import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
w0 = dict(np.load("base.npz")); W8 = w0["8.weight"]
h = int(sys.argv[1]); thr = float(sys.argv[2]) if len(sys.argv)>2 else 3.0
print(f"W8[:,{h}] =", " ".join(f"{ACT[a]}:{W8[a,h]:+.3f}" for a in range(12)))
for call in ("009",):
    t, r = load(call); L = labels(t)
    H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]; g = ~t["random"]
    a = H[:,h]; on = a > thr
    print(f"call {call}: active(>{thr}) in {on.sum()} states; by x/100:", " ".join(f"{i}:{c}" for i,c in enumerate(np.bincount(x[on]//100, minlength=33)) if c))
    dr = L["dr"]
    for name, m in (("falling in air", (dr>0)&L["air"]), ("just landed", (dr>0)&L["ground"]), ("ground stable", (dr==0)&L["ground"]), ("rising", dr<0), ("apex", (dr==0)&L["air"])):
        mm = on & m & L["has_m"]
        print(f"   {name:14s}: {mm.sum():4d} of {(m&L['has_m']).sum():5d}   rows of Mario: {np.bincount(L['mr'][mm], minlength=13) if mm.sum() else ''}")
    print("   greedy actions when on:", np.bincount(act[on&g], minlength=12))
    # list some examples
    idx = np.flatnonzero(on)
    print("   examples (ep, x, row, dr, ground, act, activation, margin bestA-bestNonA):")
    A = [2,4,5,7,9]; NA = [0,1,3,6,8,10,11]
    for i in idx[:: max(1, len(idx)//25)]:
        print(f"     ep{ep[i]:2d} x={x[i]:5d} r={L['mr'][i]:2d} dr={dr[i]:+d} {'G' if L['ground'][i] else 'a'} {ACT[act[i]]:6s}{'*' if t['random'][i] else ' '} h={a[i]:5.1f} mA={q[i,A].max()-q[i,NA].max():+.2f}")
