import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]; act = t["action"]; ep = t["episode"]
bs = H[:,edits.BB].sum(1)
Aset = edits.A_ACT; nonA = edits.NONA
m_A = q[:,Aset].max(1) - q[:,nonA].max(1)
isA = np.isin(act, Aset)
n = len(act)
# landing events: index i where Mario is on ground (stable or jland) and at i-1 was in the air
land = [i for i in range(1,n) if ep[i]==ep[i-1] and L["has_m"][i] and L["has_m"][i-1] and L["ground"][i] and L["air"][i-1]]
print("landings:", len(land))
held = [i for i in land if isA[i-1]]            # A pressed during the decision in which he landed
print("landings with A held (A in last airborne decision):", len(held))
# among them: next ground decisions choose A (wasted)
w1 = [i for i in held if isA[i]]
print("  ... and A chosen again at the landing state (no jump possible):", len(w1))
mm = np.array([m_A[i-1] for i in held]); bb = np.array([bs[i-1] for i in held])
print("margin (QA-QnonA) at the last airborne decision, when A was chosen greedily, normal regime:")
gh = [i for i in held if not t["random"][i-1] and bs[i-1]>150]
x = np.array([m_A[i-1] for i in gh]); print("  n", len(x), "quantiles", np.round(np.quantile(x,[.1,.25,.5,.75,.9]),2), " frac<2:", (x<2).mean(), "frac<4:", (x<4).mean(), "frac<8:", (x<8).mean())
gh2 = [i for i in held if not t["random"][i-1] and bs[i-1]<=150]
print("  silent/semi regime n", len(gh2))
# the same for the decision before that (2 before landing)
# deaths within 6 decisions after a held landing
last = {e: np.flatnonzero(ep==e)[-1] for e in range(30)}
died = [e for e in range(30) if r["episodes"][e]["end"]=="died"]
cnt = 0
for e in died:
    li = last[e]
    hs = [i for i in held if ep[i]==e and li-i <= 8]
    if hs:
        cnt += 1
        i = hs[-1]
        print(f"  ep{e:2d} died at x={t['x_before'][li]}: landing with A held {li-i} decisions before death (x={t['x_before'][i]}), margin at last air decision {m_A[i-1]:.2f}, rand={bool(t['random'][i-1])}, bs={bs[i-1]:.0f}")
print("deaths within 8 decisions after an A-held landing:", cnt, "of", len(died))
