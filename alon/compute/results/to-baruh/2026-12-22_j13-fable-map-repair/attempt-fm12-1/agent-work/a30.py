import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
w0 = dict(np.load("base.npz")); W8 = w0["8.weight"]; b8 = w0["8.bias"]
t, r = load("000"); L = labels(t)
H = t["hidden"]; q = t["q"]; act = t["action"]; g = ~t["random"]; x = t["x_before"]; ep = t["episode"]
d = W8[8] - W8[3]            # L+B minus R+B, per unit
ground = L["ground"] & L["has_m"]
zones = {"pit2 approach x1300-1345": ground & (x>=1300) & (x<=1345),
         "pipe2 approach x495-540": ground & (x>=495) & (x<=540),
         "first goomba x150-260": ground & (x>=150) & (x<=260),
         "pit1 approach x1000-1060": ground & (x>=1000) & (x<=1060),
         "x1440-1500": ground & (x>=1440) & (x<=1500)}
print("bias diff L+B - R+B:", b8[8]-b8[3])
C = H * d[None,:]
tops = {}
for name, m in zones.items():
    mb = m & (act==8) & g        # braking chosen
    mn = m & (act!=8) & g
    print(f"\n{name}: states {m.sum()}, L+B chosen {mb.sum()}; mean Q[L+B]-Q[R+B]: when chosen {(q[mb,8]-q[mb,3]).mean():+.2f}, otherwise {(q[mn,8]-q[mn,3]).mean():+.2f}")
    cm = C[mb].mean(0); order = np.argsort(-cm)[:12]
    tops[name] = order
    print("   top + units when braking: " + " ".join(f"{h}:{cm[h]:+.2f}" for h in order))
    order2 = np.argsort(cm)[:8]
    print("   top - units when braking: " + " ".join(f"{h}:{cm[h]:+.2f}" for h in order2))
# cross table: mean contribution of the pit2 top units in each zone (braking states and all states)
names = list(zones)
u = list(tops[names[0]])
print("\nunit | contribution to (L+B - R+B) when braking, per zone:", " | ".join(n.split()[0] for n in names), "|| weight d | mean act in all normal states")
bs = H[:,edits.BB].sum(1)
for h in u:
    row = []
    for n in names:
        mb = zones[n] & (act==8) & g
        row.append(C[mb,h].mean() if mb.sum() else np.nan)
    print(f"{h:4d} | " + " ".join(f"{v:+6.2f}" for v in row) + f" || {d[h]:+.3f} | {H[bs>150,h].mean():.2f}")
