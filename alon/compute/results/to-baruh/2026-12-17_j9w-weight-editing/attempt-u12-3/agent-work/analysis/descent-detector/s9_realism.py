"""(a) Realism of the synthetic probe: for real near-scroll DOWN/UP rows, rebuild the input synthetically (panorama
background at each frame's real scroll + template Mario at the locator's real feet row of each frame) and compare with
the real conv features (correlation over the 3136 features; error at Mario's cells vs elsewhere).
(b) Transfer: does the synthetic DOWN-UP difference predict the real DOWN-UP difference? For each probe height, the
probe's top-3 D>U and top-3 U>D features (chosen on synthetic data only) -> signed sum (each / real p95), evaluated
on real rows of the matching band (AUC D>U). Statistics only. -> s9_realism.txt"""
import numpy as np

from auclib import OUT, ROOT, auc, load0
from s7_sprite import PX, bg_frame
from probelib import S_ALL as S_all, conv, paste, stack_index

lines = []


def P(s=""):
    lines.append(s)
    print(s)


d, t = load0()
idx, _valid, _pos = stack_index(t)
loc = np.load(ROOT / "work/analysis/jump-phase/loc.npz")
yall = loc["y"]
near = (d["m"] >= 112) & (d["m"] <= 118)
rng = np.random.default_rng(7)
cand = np.flatnonzero(near & ((d["phase"] == 1) | (d["phase"] == 2)) & (d["y"] <= 70))
pick = rng.choice(cand, 120, replace=False)
syn, synN = [], []
for j in pick:
    r = d["rows"][j]
    col = int(round(d["m"][j] / PX)) + 2
    fr, frN = [], []
    for k in range(4):
        rk = idx[r, k]
        b = bg_frame(S_all[rk], t["picture"][rk].astype(np.float32))
        fr.append(np.clip(np.rint(paste(b, int(yall[rk]), col)), 0, 255).astype(np.uint8))
        frN.append(np.clip(np.rint(b), 0, 255).astype(np.uint8))
    syn.append(np.stack(fr))
    synN.append(np.stack(frN))
Fs = conv(np.stack(syn))
FsN = conv(np.stack(synN))
Fr = d["feat"][pick]
cors = [np.corrcoef(a, b)[0, 1] for a, b in zip(Fs, Fr)]
P(f"(a) realism on {len(pick)} real UP/DOWN rows: corr(real, synthetic) over 3136 features: median {np.median(cors):.3f}, "
  f"p10 {np.percentile(cors, 10):.3f}")
err = np.abs(Fs - Fr).mean(0)
p95 = np.percentile(d["feat"][near], 95, axis=0) + 1e-3
P(f"    mean |real - synthetic| / p95, averaged over features: {np.mean(err / p95):.3f}; Mario effect in the same "
  f"synthetic rows mean |F(with Mario) - F(no Mario)| / p95: {np.mean(np.abs(Fs - FsN).mean(0) / p95):.3f}")
# does the synthetic Mario effect correlate with the real (real - no-Mario synthetic) effect?
eff_syn = (Fs - FsN)
eff_real = (Fr - FsN)
cc = [np.corrcoef(a, b)[0, 1] for a, b in zip(eff_syn, eff_real) if a.std() > 0 and b.std() > 0]
P(f"    corr(synthetic Mario effect, real minus no-Mario background) per row: median {np.median(cc):.3f}")

# (b) transfer of probe-selected features to real bands
z = np.load(OUT / "probe.npz")
meta = z["meta"]
dDU = z["DOWN"] - z["UP"]
F, ph, y = d["feat"], d["phase"], d["y"]
nearR = (d["m"] >= 100) & (d["m"] <= 125)
P("\n(b) transfer: probe-selected features (top-3 D>U, top-3 U>D by mean diff/p95 at that height), signed sum on real rows")
P(" probe y  real band   nD  nU   AUC(D>U) real   [single-feature real AUCs]")
for yy, (lo, hi) in zip([30, 36, 42, 48, 54, 60, 66], [(24, 33), (33, 39), (39, 45), (45, 51), (51, 57), (57, 63), (63, 70)]):
    s = meta[:, 1] == yy
    rel = dDU[s].mean(0) / p95
    pos = np.argsort(-rel)[:3]
    neg = np.argsort(rel)[:3]
    det = (F[:, pos] / p95[pos]).sum(1) - (F[:, neg] / p95[neg]).sum(1)
    b = nearR & (y >= lo) & (y < hi)
    D, U = b & (ph == 2), b & (ph == 1)
    a = auc(det[D][:, None], det[U][:, None])[0]
    singles = [auc(F[D][:, [jf]], F[U][:, [jf]])[0] for jf in list(pos) + list(neg)]
    P(f"  y={yy}   [{lo},{hi})   {D.sum():3d} {U.sum():3d}    {a:.3f}        " + " ".join(f"{v:.2f}" for v in singles))
(OUT / "s9_realism.txt").write_text("\n".join(lines), encoding="utf-8")
