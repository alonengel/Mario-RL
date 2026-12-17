"""Temporal selectivity probe: paste Mario into ONE of the 4 pictures only (k = 0 oldest .. 3 newest), at feet row y,
on real panorama backgrounds (120 near-scroll stacks), and compare with no Mario. Effect E_k = F(Mario in k) - F(none),
per feature / p95real. Per channel: summed positive and negative effect over the cells around Mario (cols 2-4, rows
rM-1..rM+1) for each k -> does any channel see Mario's PAST positions but not his current one (or vice versa)?
-> s12_temporal_probe.txt, temporal_probe.npz"""
import numpy as np

from auclib import OUT, load0
from probelib import PX, S_ALL, bg_frame, conv, paste, stack_index

lines = []


def P(s=""):
    lines.append(s)
    print(s)


d, t = load0()
idx, _v, _p = stack_index(t)
p95 = np.percentile(d["feat"][(d["m"] >= 100) & (d["m"] <= 125)], 95, axis=0) + 1e-3
near = np.flatnonzero((d["m"] >= 112) & (d["m"] <= 118))
rng = np.random.default_rng(11)
bgs = rng.choice(near, 120, replace=False)
YS = [36, 42, 48, 54, 60, 66]
stacks = {k: [] for k in range(5)}  # 0..3 = Mario only in that picture, 4 = none
meta = []
for j in bgs:
    r = d["rows"][j]
    fb = [bg_frame(S_ALL[idx[r, k]], t["picture"][idx[r, k]].astype(np.float32)) for k in range(4)]
    col = int(round(d["m"][j] / PX)) + 2
    for y in YS:
        for k in range(5):
            fr = [paste(fb[q], y, col) if q == k else fb[q] for q in range(4)]
            stacks[k].append(np.stack([np.clip(np.rint(a), 0, 255).astype(np.uint8) for a in fr]))
        meta.append((j, y))
meta = np.array(meta)
Fk = {k: conv(np.stack(v)) for k, v in stacks.items()}
np.savez(OUT / "temporal_probe.npz", meta=meta, **{f"F{k}": v for k, v in Fk.items()})
ALIVE = [2, 4, 6, 8, 15, 24, 25, 26, 38, 40, 46, 48, 51, 53, 54, 56, 63]
P("Mario pasted in ONE picture only; effect = mean over backgrounds of (F - F_none)/p95, summed over the cells around"
  " Mario (rows rM-1..rM+1, cols 2-4). Columns: picture k=0 (oldest) .. 3 (newest). '+' sum of positive effects, '-' of"
  " negative effects; heights pooled.")
P(" ch |   k=0 (+/-)     k=1 (+/-)     k=2 (+/-)     k=3 (+/-)   | newest share of |effect|")
E = {k: np.zeros((len(meta), 3136)) for k in range(4)}
for k in range(4):
    E[k] = (Fk[k] - Fk[4]) / p95
rows_tab = []
for c in ALIVE:
    pos = np.zeros(4)
    neg = np.zeros(4)
    for y in YS:
        s = meta[:, 1] == y
        rM = int(np.clip(np.rint((y - 2.5 - 17.5) / 8), 0, 6))
        cells = [c * 49 + r * 7 + kk for r in range(max(0, rM - 1), min(6, rM + 1) + 1) for kk in (2, 3, 4)]
        for k in range(4):
            v = E[k][s][:, cells].mean(0)
            pos[k] += v[v > 0].sum()
            neg[k] += v[v < 0].sum()
    tot = pos - neg
    share = tot[3] / tot.sum()
    rows_tab.append((c, pos, neg, share))
    P(f" {c:2d} | " + "  ".join(f"{pos[k]:+5.2f}/{neg[k]:+5.2f}" for k in range(4)) + f" |  {share:.2f}")
P("\nper-frame total |effect| over ALL features (heights pooled): " + " ".join(
    f"k={k}: {np.abs(E[k]).mean(0).sum():.1f}" for k in range(4)))
(OUT / "s12_temporal_probe.txt").write_text("\n".join(lines), encoding="utf-8")
