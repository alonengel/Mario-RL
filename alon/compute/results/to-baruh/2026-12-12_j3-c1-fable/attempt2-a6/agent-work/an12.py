import numpy as np, sys
from PIL import Image, ImageDraw
t = np.load("log/calls/000/trace.npz"); z = np.load("work/feats_000.npz")
f = z["f"].reshape(-1, 64, 7, 7); valid = z["valid"]
x = t["x_before"]; ep = t["episode"]; q = t["q"]; dq = q[:,1]-q[:,0]
u = f[:, 40, 6, 6] - f[:, 40, 6, 5]
for lo, hi in ((440, 510), (740, 860), (1940, 2000)):
    m = np.flatnonzero(valid & (u > 0.05) & (x >= lo) & (x < hi))
    xs, cnt = np.unique(x[m], return_counts=True)
    print(lo, hi, "n", m.size, "eps", np.unique(ep[m]), "x values:", dict(zip(xs.tolist(), cnt.tolist())), "u mean", u[m].mean(), "max", u[m].max(), "dq mean", dq[m].mean())
# save example pictures
sel = []
for lo, hi in ((440, 510), (740, 800), (800, 860), (1940, 2000)):
    m = np.flatnonzero(valid & (u > 0.05) & (x >= lo) & (x < hi))
    sel += [m[0], m[len(m)//2]]
S = 4
img = Image.new("L", (len(sel)*(84*S+2), 84*S+14), 0); d = ImageDraw.Draw(img)
for i, idx in enumerate(sel):
    img.paste(Image.fromarray(t["picture"][idx]).resize((84*S, 84*S), Image.NEAREST), (i*(84*S+2), 14))
    d.text((i*(84*S+2)+2, 1), f"e{ep[idx]} x{x[idx]} u{u[idx]:.2f} dq{dq[idx]:+.1f}", fill=255)
img.save("work/u_fire.png"); print(img.size)
