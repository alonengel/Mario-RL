import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels; from spec import specific
w = dict(np.load("work/trial2.npz")); W8 = w["8.weight"]
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
pref = W8[A].mean(0) - W8[NA].mean(0)
allH = []; alltg = []; info = []
for call in ("005","006","008"):
    t, r = load(call); L = labels(t)
    H = t["hidden"]; q = t["q"]; x = t["x_before"]; ep = t["episode"]; act = t["action"]
    mA = q[:,A].max(1) - q[:,NA].max(1)
    # premature jump: in the air (rising or apex) at x 1300..1350 (the normal jump starts at 1345-1362 from the ground)
    tg = (x>=1305)&(x<=1350)&L["air"]&(L["mr"]>=7)&(L["mr"]<=9)&(L["dr"]<=0)
    for i in np.flatnonzero(tg):
        info.append(f"call {call} ep{ep[i]:2d} x={x[i]} row {L['mr'][i]} dr={L['dr'][i]:+d} {ACT[act[i]]}{'*' if t['random'][i] else ''} mA={mA[i]:+.2f} h438={H[i,438]:.1f} -> episode ends {r['episodes'][ep[i]]['max_x']}")
    allH.append(H); alltg.append(tg)
for s in info: print(s)
H = np.concatenate(allH); tg = np.concatenate(alltg)
order = specific(H, tg, top=12, label="[premature jump before pit 2, rising]")
for h in order: print(f"  unit {h:4d}: A-pref {pref[h]:+.3f} act in targets {np.round(H[tg][:,h],1)}")
