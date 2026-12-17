"""goomba1: visualize locator results. python viewloc.py OUT EP S0 S1 [--rows R0 R1] [--scale S] [--ncol N]"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "work" / "agents" / "goomba1"
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from png import tile, write_png

NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("ep", type=int)
p.add_argument("s0", type=int)
p.add_argument("s1", type=int)
p.add_argument("--rows", type=int, nargs=2, default=[28, 84])
p.add_argument("--scale", type=int, default=4)
p.add_argument("--ncol", type=int, default=6)
a = p.parse_args()
t = np.load(ROOT / "log" / "calls" / "000" / "trace.npz")
pic, x, ep, step, act, rnd = t["picture"].astype(np.int16), t["x_before"], t["episode"], t["step"], t["action"], t["random"]
L = np.load(OUT / "loc.npz")
bgsel = np.load(OUT / "bg_sel.npy")
bgidx = np.load(OUT / "bg_idx.npy")
pos = {int(i): k for k, i in enumerate(bgidx)}
imgs = []
for s in range(a.s0, a.s1 + 1):
    w = np.flatnonzero((ep == a.ep) & (step == s))
    if not len(w):
        continue
    i = w[0]
    P = pic[i]
    g = np.clip((P - 137) * 2 + 140, 0, 255).astype(np.uint8)
    rgb = np.stack([g, g, g], -1)
    if i in pos:
        B = bgsel[pos[i]]
        diff = (np.abs(P - B) > 12) & (B >= 0)
        diff[:28] = False
        diff[73:] = False
        rgb[diff] = (rgb[diff] * 0.5 + np.array([120, 0, 0])).astype(np.uint8)
    if L["m_top"][i] >= 0:
        r0, r1, c0, c1 = L["m_top"][i], L["m_bot"][i], L["m_l"][i], L["m_r"][i]
        rgb[r0:r1 + 1, c0] = (0, 255, 0); rgb[r0:r1 + 1, c1] = (0, 255, 0)
        rgb[r0, c0:c1 + 1] = (0, 255, 0); rgb[r1, c0:c1 + 1] = (0, 255, 0)
    if L["g_l"][i] >= 0:
        c0, c1 = L["g_l"][i], L["g_r"][i]
        rgb[73, c0:c1 + 1] = (0, 80, 255)
        rgb[74, c0:c1 + 1] = (0, 80, 255)
    imgs.append(rgb[a.rows[0]:a.rows[1]])
    print(f"step {s} x {x[i]} cam {L['cam'][i]} act {NAMES[act[i]]}{'*' if rnd[i] else ''} mario rows {L['m_top'][i]}-{L['m_bot'][i]} cols {L['m_l'][i]}-{L['m_r'][i]} (pred {L['mcol'][i]:.1f}) goomba cols {L['g_l'][i]}-{L['g_r'][i]}")
write_png(ROOT / "work" / "img" / f"goomba1_{a.out}.png", tile(imgs, a.ncol), scale=a.scale)
print("wrote", f"work/img/goomba1_{a.out}.png")
