import sys; sys.path.insert(0,"work")
from lib import *
def labels(t):
    pic = t["picture"]; n = len(pic); ep = t["episode"]; x = t["x_before"]
    L = {k: np.zeros(n, bool) for k in ("has_m","ground","wall_r","wall_l","same4","air","pit_below")}
    mr = np.full(n, -1); mc = np.full(n, -1)
    for i in range(n):
        p = pic[i]; rc = np.argwhere(p==3)
        if len(rc)==0: continue
        r, c = rc[-1]; mr[i]=r; mc[i]=c; L["has_m"][i]=True
        below = p[r+1, c] if r+1 < 13 else 0
        L["ground"][i] = below==1
        L["air"][i] = below!=1
        if c+1 < 16: L["wall_r"][i] = p[r, c+1]==1
        if c-1 >= 0: L["wall_l"][i] = p[r, c-1]==1
        L["pit_below"][i] = (p[r+1:, c]==0).all()
        if i>=3 and ep[i-3]==ep[i]:
            L["same4"][i] = all((pic[i-k]==p).all() for k in (1,2,3))
    # vertical motion: row change vs previous decision
    dr = np.zeros(n, int); dx = np.zeros(n, int)
    for i in range(1, n):
        if ep[i-1]==ep[i] and mr[i]>=0 and mr[i-1]>=0:
            dr[i] = mr[i]-mr[i-1]
        if ep[i-1]==ep[i]: dx[i] = x[i]-x[i-1]
    L["mr"]=mr; L["mc"]=mc; L["dr"]=dr; L["dx"]=dx
    return L
