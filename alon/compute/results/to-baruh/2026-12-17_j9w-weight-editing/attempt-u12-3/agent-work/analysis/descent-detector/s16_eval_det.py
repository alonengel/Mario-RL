"""Offline separation of the hand-built detector (unit 3) on call 000, from EXACT float32 conv features.
Firing rate (h > 0) and mean activation by phase (GROUND / UP / DOWN / LAND), HIGH (Qmax > 20) vs LOW, height band,
screen-x band; ascent-decision index 1..8; rank AUCs of the pre-activation. -> s16_eval_det.txt, det_act_000.npz"""
import numpy as np

from auclib import OUT, ROOT, auc, load0
import sys
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from common import conv_features  # noqa: E402

d, t = load0()
w = np.load(OUT / "det_w7row.npy")
b = float(np.load(OUT / "det_b7.npy"))
rows_x, Fx = conv_features(t)
assert (rows_x == d["rows"]).all()
z = Fx @ w + b
z16 = d["feat"] @ w + b
h = np.maximum(z, 0)
np.savez(OUT / "det_act_000.npz", rows=d["rows"], z=z)
ph, y, m, land, qmax = d["phase"], d["y"], d["m"], d["land"], d["qmax"]
pi = np.load(OUT / "phase_index.npz")
asc, desc = pi["asc"], pi["desc"]
lines = []


def P(s=""):
    lines.append(s)
    print(s)


P(f"exact vs float16-cache pre-activation: max |diff| {np.abs(z - z16).max():.4f}")
HIGH = qmax > 20
groups = {"GROUND": ph == 0, "UP": ph == 1, "DOWN": ph == 2, "LAND": land & (ph == 2)}
P("\nfiring rate (h>0) / mean activation, by phase and regime (all rebuilt rows):")
P(" regime        " + "  ".join(f"{k:>16s}" for k in groups))
for rname, rm in (("HIGH Qmax>20", HIGH), ("LOW Qmax<=20", ~HIGH), ("HIGH near-scroll", HIGH & (m >= 100) & (m <= 125)),
                  ("all m>0", m > 0)):
    s = []
    for k, g in groups.items():
        sel = rm & g
        s.append(f"{(h[sel] > 0).mean():5.3f} / {h[sel].mean():5.3f} n{sel.sum():<5d}" if sel.any() else " " * 16)
    P(f" {rname:16s} " + "  ".join(s))
P("\nby feet-row band (all m>0 rows): firing rate G / U / D / LAND")
for lo, hi in ((16, 40), (40, 48), (48, 56), (56, 64), (64, 72), (72, 90)):
    bb = (m > 0) & (y >= lo) & (y < hi)
    s = []
    for k, g in groups.items():
        sel = bb & g
        s.append(f"{(h[sel] > 0).mean():.3f}(n{sel.sum()})" if sel.sum() else "   -   ")
    P(f"  y [{lo},{hi}): " + "  ".join(s))
P("\nby screen-x band: firing rate G / U / D / LAND")
for lo, hi in ((0, 1), (1, 100), (100, 126), (126, 300)):
    bb = (m >= lo) & (m < hi)
    s = []
    for k, g in groups.items():
        sel = bb & g
        s.append(f"{(h[sel] > 0).mean():.3f}(n{sel.sum()})" if sel.sum() else "   -   ")
    P(f"  m [{lo},{hi}): " + "  ".join(s))
P("\nUP rows by ascent decision (1 = first UP picture), firing rate [all m>0 | HIGH]:")
P("  " + "  ".join(f"a{a}: {(h[(ph == 1) & (asc == a) & (m > 0)] > 0).mean():.3f} | "
                   f"{(h[(ph == 1) & (asc == a) & HIGH] > 0).mean():.3f}" for a in range(1, 9)))
e4 = (ph == 1) & (asc >= 1) & (asc <= 4)
P(f"  ascent decisions 1-4 overall: all rows {(h[e4] > 0).mean():.3f} (n{e4.sum()}), m>0 {(h[e4 & (m > 0)] > 0).mean():.3f}, "
  f"HIGH {(h[e4 & HIGH] > 0).mean():.3f} (n{(e4 & HIGH).sum()})")
P("DOWN rows by descent decision (1 = first DOWN picture), firing rate [m>0]: " + "  ".join(
    f"d{a}: {(h[(ph == 2) & (desc == a) & (m > 0)] > 0).mean():.3f}(n{((ph == 2) & (desc == a) & (m > 0)).sum()})" for a in range(1, 6)))
P("\nrank AUC of the pre-activation (near-scroll m 100..125 | all m>0):")
for name, A, B in (("DOWN vs UP", ph == 2, ph == 1), ("DOWN vs GROUND", ph == 2, ph == 0),
                   ("late DOWN (feet>=58) vs early UP (asc 1-4)", (ph == 2) & (y >= 58), e4),
                   ("LAND vs early UP", land & (ph == 2), e4), ("late DOWN vs GROUND", (ph == 2) & (y >= 58), ph == 0)):
    a1 = auc(z[A & (m >= 100) & (m <= 125)][:, None], z[B & (m >= 100) & (m <= 125)][:, None])[0]
    a2 = auc(z[A & (m > 0)][:, None], z[B & (m > 0)][:, None])[0]
    P(f"  {name:42s} {a1:.3f} | {a2:.3f}")
P("\nper height band, AUC(DOWN vs UP) near scroll: " + "  ".join(
    f"[{lo},{hi}) {auc(z[(ph == 2) & (y >= lo) & (y < hi) & (m >= 100) & (m <= 125)][:, None], z[(ph == 1) & (y >= lo) & (y < hi) & (m >= 100) & (m <= 125)][:, None])[0]:.3f}"
    for lo, hi in ((16, 40), (40, 48), (48, 56), (56, 64), (64, 72))))
P("\nactivation level among FIRING rows (h>0), HIGH regime: median / p75 / max")
for k, g in groups.items():
    sel = HIGH & g & (h > 0)
    if sel.any():
        P(f"  {k:7s} n{sel.sum():4d}  {np.median(h[sel]):.3f} / {np.percentile(h[sel], 75):.3f} / {h[sel].max():.3f}")
(OUT / "s16_eval_det.txt").write_text("\n".join(lines), encoding="utf-8")
