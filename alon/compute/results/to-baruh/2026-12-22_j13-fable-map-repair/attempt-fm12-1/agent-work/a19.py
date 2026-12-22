import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
t, r = load("000"); L = labels(t)
H = t["hidden"]
has = L["has_m"]; nf = ~L["same4"]
# two-step history for ground: stable = on ground and dr==0 for this and previous decision
dr = L["dr"]; prev_dr = np.roll(dr,1); prev_dr[0]=0
desc = has & (dr>0) & L["air"]
jl = has & (dr>0) & L["ground"]
gs = has & (dr==0) & L["ground"] & nf
gs2 = gs & (prev_dr==0)
asc = has & (dr<0)
apex = has & (dr==0) & L["air"]
cl = [("descA",desc),("jland",jl),("gstab",gs),("gstab2",gs2),("asc",asc),("apex",apex)]
print("n:", {k:int(v.sum()) for k,v in cl})
live = np.flatnonzero((H>0).mean(0) > 0.002)
rows=[]
for h in live:
    a = H[:,h]
    m = [a[v].mean() for _,v in cl]; f = [(a[v]>0.5).mean() for _,v in cl]
    rows.append((h, m, f))
def show(title, key):
    print(title); print("unit | mean: descA jland gstab gstab2 asc apex | frac>0.5: same order")
    for h,m,f in sorted(rows, key=key)[:22]:
        print(f"{h:4d} | " + " ".join(f"{x:6.2f}" for x in m) + " | " + " ".join(f"{x:.2f}" for x in f))
show("== falling-selective: high frac in descA, low in gstab2 & asc", lambda z: -(z[2][0] - z[2][3] - z[2][4]))
show("== ground-selective: high frac in gstab2, low in descA & asc & apex", lambda z: -(z[2][3] - z[2][0] - z[2][4] - z[2][5]))
show("== not-ascending: high in descA and gstab2, low in asc", lambda z: -(min(z[2][0], z[2][3]) - z[2][4]))
show("== ascending-selective", lambda z: -(z[2][4] - z[2][0] - z[2][3]))
