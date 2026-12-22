"""Units that are on when Mario is in the air, not rising, with an enemy ahead - and off when he stands with an
enemy ahead (there he must be able to jump) and off while he rises. Awake states of calls 0, 2, 3, 4."""
import numpy as np

from phases import setup

np.set_printoptions(linewidth=220, precision=2, suppress=True)
H, Q, OKS, RK, BELOW, STAND, NEAR, ROW = [], [], [], [], [], [], [], []
for call in (0, 2, 3, 4):
    f, valid, L, since, rk, stand, prel, prel2, t = setup(call)
    non = (t["hidden"] > 0.05).sum(1)
    pic = t["picture"]
    n = len(pic)
    near = np.zeros(n, bool)
    for i in range(n):
        r, c = L["row"][i], L["col"][i]
        if r >= 0:
            near[i] = (pic[i][max(r - 1, 0):11, c + 1:c + 6] == 2).any()
    H.append(t["hidden"]); OKS.append(valid & L["ok"] & (non >= 20)); RK.append(rk); BELOW.append(L["below"]); STAND.append(stand); NEAR.append(near); ROW.append(L["row"])
h, ok, rk, below, stand, near, row = (np.concatenate(v) for v in (H, OKS, RK, BELOW, STAND, NEAR, ROW))
air_en = ok & ~below & (rk < 0) & near            # in the air, not rising, enemy ahead
air_en_low = air_en & (row >= 8)
stand_en = ok & stand & near
stand_no = ok & stand & ~near
rise = ok & (rk >= 0)
air_no = ok & ~below & (rk < 0) & ~near
print("n: air+enemy", air_en.sum(), " of them rows 8-9:", air_en_low.sum(), " standing+enemy", stand_en.sum(), " standing no enemy", stand_no.sum(), " rising", rise.sum(), " air no enemy", air_no.sum())
th = 0.5
on = lambda m: (h[m] > th).mean(0)
score = on(air_en) - np.maximum(on(stand_en), on(rise))
print("unit | on: air+enemy  (rows 8-9)  standing+enemy  rising  standing-no-enemy  air-no-enemy | mean act air+enemy")
for u in np.argsort(-score)[:20]:
    print(f"{u:4d} |    {on(air_en)[u]:.2f}        {on(air_en_low)[u]:.2f}        {on(stand_en)[u]:.2f}         {on(rise)[u]:.2f}       {on(stand_no)[u]:.2f}            {on(air_no)[u]:.2f}     | {h[air_en, u].mean():.2f}")
best = np.argsort(-score)[:6]
print("any of the first 6 on: air+enemy %.2f, rows 8-9 %.2f, standing+enemy %.2f, rising %.2f" % ((h[air_en][:, best] > th).any(1).mean(), (h[air_en_low][:, best] > th).any(1).mean(), (h[stand_en][:, best] > th).any(1).mean(), (h[rise][:, best] > th).any(1).mean()))
