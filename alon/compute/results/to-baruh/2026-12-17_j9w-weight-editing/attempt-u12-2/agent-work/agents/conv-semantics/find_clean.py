"""Find frames with fewest non-sky pixels in rows 30..71 (candidate clean backgrounds)."""
import numpy as np
from common import ROOT

t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
pic, ep, st, x = t["picture"], t["episode"], t["step"], t["x_before"]
cnt = (pic[:, 30:72, :] != 137).sum((1, 2))
o = np.argsort(cnt)[:15]
for i in o:
    print(i, ep[i], st[i], x[i], cnt[i])
