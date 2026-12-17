"""Where does unit 139 fire? Top rows montage (outside x150-345) + vertical motion of Mario (sky-band blob)."""
from fg import *  # noqa
from mont import labeled_tile, save
from detect import mario_air

t, res, w = load_all()
H = t["hidden"].astype(np.float64)
ep, x, a, q = t["episode"], t["x_before"], t["action"], t["q"]
h = H[:, 139]
print("unit 139 active on %.3f of rows; by x-range (frac active, mean when active):" % np.mean(h > 0))
for lo, hi in [(0, 150), (150, 345), (345, 600), (600, 760), (760, 1000), (1000, 1300), (1300, 3300)]:
    s = (x >= lo) & (x < hi)
    if s.sum():
        print(f"  x[{lo},{hi}) n={s.sum():5d}  frac {np.mean(h[s] > 0):.3f}  mean|act {h[s][h[s] > 0].mean() if np.any(h[s] > 0) else 0:.1f}"
              f"  n(h>5) {np.sum(h[s] > 5)}")
qm = q.max(1)
print("h139>5 by regime: LOW", np.sum((h > 5) & (qm <= 5)), " MID", np.sum((h > 5) & (qm > 5) & (qm <= 50)), " HIGH", np.sum((h > 5) & (qm > 50)))
# vertical motion for rows with h>5 (where the sky-band detector sees Mario in this and the previous row)
pos = {}
for e in range(30):
    for p, i in enumerate(ep_rows(t, e)):
        pos[i] = p
mot = {"desc": 0, "rise": 0, "flat": 0, "nodet": 0}
for i in np.flatnonzero(h > 5):
    if pos[i] == 0:
        continue
    m1, m0 = mario_air(t["picture"][i]), mario_air(t["picture"][i - 1])
    if m1 and m0:
        k = "desc" if m1[0] > m0[0] else ("rise" if m1[0] < m0[0] else "flat")
    else:
        k = "nodet"
    mot[k] += 1
print("Mario vertical motion (sky-band blob top, this vs previous row) for h139>5 rows:", mot)
top = np.argsort(-h)
sel = [i for i in top if not (150 <= x[i] <= 345)][:21]
tiles = [labeled_tile(t["picture"][i], f"E{ep[i]}P{pos[i]}X{x[i]} {SHORT[a[i]]} H{h[i]:.0f}", scale=2) for i in sel]
save(HERE / "u139_top.png", tiles, 7)
for i in sel:
    print(f"  e{ep[i]} p{pos[i]} x{x[i]} {SHORT[a[i]]} h139={h[i]:.1f} Qmax={q[i].max():.1f}")
