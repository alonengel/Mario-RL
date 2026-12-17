"""Synthetic probe (protected conv layers only, no game play): same background, same newest Mario position, only the
older Mario copies differ. Backgrounds = panorama at the real per-frame scroll of 150 recorded near-scroll stacks
(HUD rows from the real frames). Mario = median real sprite template (sprite.npz), pasted at screen column of the
row. Trajectories (feet rows, oldest -> newest), newest feet y in {30,36,42,48,54,60,66}:
  DOWN: y-18, y-12, y-6, y      UP: min(72,y+15), min(72,y+10), y+5, y      STATIC: y,y,y,y      NONE: no Mario
Per feature: sign consistency of F(DOWN) - F(UP) over (background, height) and the mean difference relative to the
real-data p95 of that feature. Saves probe.npz; prints -> s8_probe.txt."""
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

from auclib import OUT, ROOT, load0, load_weights
from s7_sprite import PX, bg_frame

sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import stack_index  # noqa: E402

lines = []


def P(s=""):
    lines.append(s)
    print(s)


d, t = load0()
loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
S_all = loc["S"]
idx, valid, pos = stack_index(t)
tm = np.load(OUT / "sprite.npz")["tmpl"]  # (9,7), feet = last row, centre col 3
w = load_weights(ROOT / "base.npz")
tw = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in w.items()}


def conv(x):
    with torch.no_grad():
        x = torch.from_numpy(x).float().div_(255.0)
        x = Fn.relu(Fn.conv2d(x, tw["0.weight"], tw["0.bias"], stride=4))
        x = Fn.relu(Fn.conv2d(x, tw["2.weight"], tw["2.bias"], stride=2))
        x = Fn.relu(Fn.conv2d(x, tw["4.weight"], tw["4.bias"])).flatten(1)
    return x.numpy()


def paste(img, feet, col):
    out = img.copy()
    for i in range(9):
        for k in range(7):
            r, c = feet - 8 + i, col - 3 + k
            if 0 <= r < 84 and 0 <= c < 84:
                out[r, c] += tm[i, k]
    return out


near = np.flatnonzero((d["m"] >= 112) & (d["m"] <= 118))
rng = np.random.default_rng(5)
bgs = rng.choice(near, 150, replace=False)
YS = [30, 36, 42, 48, 54, 60, 66]
traj = {"DOWN": lambda y: [y - 18, y - 12, y - 6, y], "UP": lambda y: [min(72, y + 15), min(72, y + 10), y + 5, y],
        "STATIC": lambda y: [y, y, y, y], "NONE": lambda y: [None] * 4}
batch = {k: [] for k in traj}
meta = []
for j in bgs:
    r = d["rows"][j]
    frames_bg = [bg_frame(S_all[idx[r, k]], t["picture"][idx[r, k]].astype(np.float32)) for k in range(4)]
    col = int(round(d["m"][j] / PX)) + 2
    for y in YS:
        for name, f in traj.items():
            fr = []
            for k, yy in enumerate(f(y)):
                im = frames_bg[k] if yy is None else paste(frames_bg[k], yy, col)
                fr.append(np.clip(np.rint(im), 0, 255).astype(np.uint8))
            batch[name].append(np.stack(fr))
        meta.append((j, y))
feats = {k: conv(np.stack(v)) for k, v in batch.items()}
meta = np.array(meta)
np.savez(OUT / "probe.npz", meta=meta, **{k: v.astype(np.float32) for k, v in feats.items()})
real_p95 = np.percentile(d["feat"][(d["m"] >= 100) & (d["m"] <= 125)], 95, axis=0) + 1e-3

# realism check: synthetic NONE/STATIC vs real features of the same rows are not identical (real Mario moves);
# compare the real row's features with the synthetic variant matching its phase at its own height later (s9).
dDU = feats["DOWN"] - feats["UP"]
cons = (dDU > 1e-6).mean(0) + 0.5 * (np.abs(dDU) <= 1e-6).mean(0)
rel = dDU.mean(0) / real_p95
mario_eff = np.abs(feats["STATIC"] - feats["NONE"]).mean(0) / real_p95
P(f"probe: {len(bgs)} backgrounds x {len(YS)} heights = {len(meta)} cases")
P(f"how much does Mario move features at all? mean |F(STATIC)-F(NONE)| / p95real: max {mario_eff.max():.3f}, "
  f"features with > 0.10: {(mario_eff > 0.10).sum()}, > 0.25: {(mario_eff > 0.25).sum()}")
dabs = np.abs(dDU).mean(0) / real_p95
P(f"DOWN vs UP: mean |F(D)-F(U)| / p95real: max {dabs.max():.3f}; features with > 0.10: {(dabs > 0.10).sum()}, "
  f"> 0.25: {(dabs > 0.25).sum()}")


def name(jf):
    return f"{jf:4d}(c{jf // 49:2d},r{(jf % 49) // 7},k{jf % 7})"


o = np.argsort(-np.abs(rel))
P("\ntop 30 features by |mean(F(D)-F(U))| / p95real:  sign consistency P(D>U), mean D, mean U, mean STATIC, NONE")
for jf in o[:30]:
    P(f" {name(jf)}  rel {rel[jf]:+.3f}  P(D>U) {cons[jf]:.2f}   D {feats['DOWN'][:, jf].mean():.2f}  "
      f"U {feats['UP'][:, jf].mean():.2f}  S {feats['STATIC'][:, jf].mean():.2f}  N {feats['NONE'][:, jf].mean():.2f}")
# per height: which features carry D>U at each height (Mario-relative?)
P("\nper newest height y: top 6 features by mean(F(D)-F(U)) / p95real (positive = DOWN larger)")
for y in YS:
    s = meta[:, 1] == y
    rr = dDU[s].mean(0) / real_p95
    cc = (dDU[s] > 1e-6).mean(0) + 0.5 * (np.abs(dDU[s]) <= 1e-6).mean(0)
    oo = np.argsort(-rr)[:6]
    uu = np.argsort(rr)[:4]
    P(f" y={y}: D>U " + "  ".join(f"{name(jf)} {rr[jf]:+.2f}/{cc[jf]:.2f}" for jf in oo))
    P(f"        U>D " + "  ".join(f"{name(jf)} {rr[jf]:+.2f}/{cc[jf]:.2f}" for jf in uu))
(OUT / "s8_probe.txt").write_text("\n".join(lines), encoding="utf-8")
