"""Unit activation by Mario's vertical phase in the first-Goomba region (x 150-420), using the sky-band blob
(top row; feet ~ top+5). Phases: rise (top decreasing), desc (top increasing, both detected), touch (prev
detected with feet>=62, now low), launch (prev low, now detected = rising out of ground band), ground (prev low,
now low, prev-prev low)."""
from fg import *  # noqa

t, res, w = load_all()
d = np.load(HERE / "s4_det.npz")
mtop = d["mtop"]
dist = np.load(HERE / "s4_dist.npy")
ep, x, a, q, rnd = t["episode"], t["x_before"], t["action"], t["q"], t["random"]
H = t["hidden"].astype(np.float64)
N = len(ep)
phase = np.array(["--"] * N, dtype=object)
for e in range(30):
    r = ep_rows(t, e)
    for k in range(2, len(r)):
        i, j, h = r[k], r[k - 1], r[k - 2]
        if not (150 <= x[i] <= 420):
            continue
        ti, tj, th = mtop[i], mtop[j], mtop[h]
        if ti >= 0 and tj >= 0:
            phase[i] = "rise" if ti < tj else ("desc" if ti > tj else "apex")
        elif ti < 0 and tj >= 0:
            phase[i] = "touch" if tj + 5 >= 62 else "lowX"
        elif ti >= 0 and tj < 0:
            phase[i] = "launch"
        elif ti < 0 and tj < 0 and th < 0:
            phase[i] = "ground"
np.save(HERE / "s4_phase.npy", phase.astype(str))
U = [139, 122, 432, 15, 228, 129, 447, 339, 70, 227, 448, 153, 305, 213, 89, 189, 399]
print("phase   n   | mean activation per unit:", " ".join(f"{u:>5d}" for u in U))
for ph in ["rise", "apex", "desc", "touch", "launch", "ground"]:
    s = phase == ph
    print(f"{ph:7s} {s.sum():4d} | " + " ".join(f"{H[s, u].mean():5.1f}" for u in U))
# desc rows near the ground (feet >= 60) vs rise rows near the ground (feet >= 60)
f = np.where(mtop >= 0, mtop + 5, -1)
for name, s in [("desc & feet>=60", (phase == "desc") & (f >= 60)), ("rise & feet>=60", (phase == "rise") & (f >= 60)),
                ("launch (rising, low)", phase == "launch"), ("touch (desc, low)", phase == "touch")]:
    print(f"{name:22s} n={s.sum():3d} | " + " ".join(f"{H[s, u].mean():5.1f}" for u in U))
# 'touch' rows split by Goomba distance
print("\nunit 139 & 15 in touch/launch/desc rows by Goomba distance:")
for ph in ["desc", "touch", "launch", "rise", "ground"]:
    for lo, hi in [(40, 99), (30, 40), (20, 30), (0, 20)]:
        s = (phase == ph) & (dist >= lo) & (dist < hi)
        if s.sum():
            print(f"  {ph:6s} d[{lo},{hi}) n={s.sum():3d}  139:{H[s, 139].mean():5.1f}  15:{H[s, 15].mean():5.1f}  122:{H[s, 122].mean():5.1f}"
                  f"  432:{H[s, 432].mean():5.1f}  acts:{dict(zip(*np.unique([SHORT[v] for v in a[s]], return_counts=True)))}")
