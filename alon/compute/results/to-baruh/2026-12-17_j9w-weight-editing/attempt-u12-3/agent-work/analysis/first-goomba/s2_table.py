"""Per-row table for the first-Goomba region (all 30 episodes): x, action, A-state, Mario air blob, Goomba col.
Writes s2_table.txt and s2_rows.npz (per-row detections for all trace rows with x in [100, 420]).
Also renders validated montages v_eE.png for the deaths and some survivors."""
import sys
from fg import *  # noqa
from mont import text_img, save
from png import upscale
from detect import goomba_cols, mario_air

t, res, w = load_all()
ep, x, a, rnd, q = t["episode"], t["x_before"], t["action"], t["random"], t["q"]
N = len(ep)
gcol = np.full(N, -1)
mbot = np.full(N, -1)
mtop = np.full(N, -1)
sel = np.flatnonzero((x >= 100) & (x <= 420))
for i in sel:
    pic = t["picture"][i]
    g = goomba_cols(pic)
    # nearest Goomba to the right of Mario's column band (>= 30)
    g = [c for c in g if c >= 30]
    gcol[i] = min(g) if g else -1
    mb = mario_air(pic)
    if mb:
        mtop[i], mbot[i] = mb[0], mb[1]
np.savez(HERE / "s2_rows.npz", gcol=gcol, mbot=mbot, mtop=mtop, sel=sel)

info = {r["episode"]: r for r in res["episodes"]}
lines = []
for e in range(30):
    r = ep_rows(t, e)
    xs = x[r]
    i0 = max(0, int(np.argmax(xs >= 150)) - 1)
    over = np.flatnonzero(xs > 345)
    i1 = int(over[0]) + 1 if len(over) else len(r)
    R = info[e]
    tag = "DEATH" if R["max_x"] < 340 else "surv"
    lines.append(f"ep {e:2d} {tag} start_steps {R['start_steps']} max_x {R['max_x']}")
    lines.append("  pos    x act    A? held  Mair  G  Qmax")
    held = 0
    for p in range(i0, i1):
        i = r[p]
        prevA = HAS_A[a[i - 1]] if p > 0 else False
        hasA = HAS_A[a[i]]
        held = held + 1 if hasA else 0
        newpress = hasA and not prevA
        lines.append(f"  {p:3d} {x[i]:4d} {SHORT[a[i]]:4s}{'*' if rnd[i] else ' '} "
                     f"{'A' if hasA else '.'}{'^' if newpress else ' '} {held:3d}   "
                     f"{mbot[i] if mbot[i] >= 0 else '--':>4} {gcol[i] if gcol[i] >= 0 else '--':>3} {q[i].max():6.1f}")
(HERE / "s2_table.txt").write_text("\n".join(lines))
print("\n".join(lines[:5]))

# validated montages
y0, y1, x0, x1, sc = 30, 80, 20, 84, 4
for e in DEATHS + [2, 9, 12, 22, 29, 26]:
    r = ep_rows(t, e)
    xs = x[r]
    i0 = max(0, int(np.argmax(xs >= 175)) - 1)
    over = np.flatnonzero(xs > 345)
    i1 = int(over[0]) + 1 if len(over) else len(r)
    tiles = []
    for p in range(i0, i1):
        i = r[p]
        pic = t["picture"][i]
        rgb = np.repeat(pic[:, :, None], 3, axis=2).copy()
        if gcol[i] >= 0:
            rgb[74:76, max(0, gcol[i] - 2):gcol[i] + 3] = (0, 120, 255)
        if mbot[i] >= 0:
            rgb[min(83, mbot[i] + 1), 36:44] = (255, 0, 0)
        crop = upscale(rgb[y0:y1, x0:x1], sc)
        lab = f"{p} x{x[i]} {SHORT[a[i]]}{'*' if rnd[i] else ''} Q{q[i].max():.0f}"
        li = text_img(lab, 2)
        strip = np.zeros((li.shape[0], crop.shape[1], 3), np.uint8)
        strip[:, :min(crop.shape[1], li.shape[1])] = li[:, :crop.shape[1]]
        tiles.append(np.concatenate([strip, crop], 0))
    save(HERE / f"v_e{e}.png", tiles, 7)
print("done")
