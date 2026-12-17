"""Do the 3136 conv features (input of Linear 7) carry the jump phase? Per-feature rank AUC (statistic, no fitting):
DOWN vs UP and DOWN vs GROUND, HIGH and LOW regime. Feature index = ch*49 + row*7 + col (7x7 grid over the picture;
grid col 2-3 covers picture columns ~24-48 where Mario usually is). Writes conv_phase.txt."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from common import cached_features, load_trace  # noqa: E402

OUT = Path(__file__).resolve().parent
t, _ = load_trace(0)
lab = np.load(OUT / "labels.npz")
rows, feat = cached_features(0)
ph = lab["phase"][rows]
qmax = t["q"].max(1)[rows]
lines = []


def P(s=""):
    lines.append(s)
    print(s)


def auc_cols(A, B):
    """rank AUC P(a > b) for every column (ties averaged) via joint ranking."""
    X = np.concatenate([A, B]).astype(np.float32)
    nA, nB = len(A), len(B)
    out = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        v = X[:, j]
        if v.max() == v.min():
            out[j] = 0.5
            continue
        order = np.argsort(v, kind="mergesort")
        sv = v[order]
        r = np.empty(len(v))
        # average ranks of ties
        uniq, start, counts = np.unique(sv, return_index=True, return_counts=True)
        avg = start + (counts + 1) / 2.0
        r[order] = np.repeat(avg, counts)
        out[j] = (r[:nA].sum() - nA * (nA + 1) / 2) / (nA * nB)
    return out


for rname, rm in (("HIGH (Qmax>20)", qmax > 20), ("LOW (Qmax<=20)", qmax <= 20)):
    D, U, G = feat[rm & (ph == 2)], feat[rm & (ph == 1)], feat[rm & (ph == 0)]
    a_du = auc_cols(D, U)
    a_dg = auc_cols(D, G)
    sep = np.minimum(np.abs(a_du - 0.5), np.abs(a_dg - 0.5)) * np.sign(a_du - 0.5) * (np.sign(a_du - 0.5) == np.sign(a_dg - 0.5))
    P(f"=== {rname}: DOWN {len(D)} UP {len(U)} GROUND {len(G)}")
    P(f" features with AUC(D>U) >= 0.75: {(a_du >= 0.75).sum()}, <= 0.25: {(a_du <= 0.25).sum()};"
      f"  AUC(D>G) >= 0.75: {(a_dg >= 0.75).sum()}, <= 0.25: {(a_dg <= 0.25).sum()}")
    P(f" best AUC(D>U) {a_du.max():.3f}  worst {a_du.min():.3f};  best AUC(D>G) {a_dg.max():.3f} worst {a_dg.min():.3f}")
    o = np.argsort(-np.abs(sep))[:10]
    P(" features separating DOWN from BOTH (same direction), top 10: feat (ch,row,col) AUC(D>U) AUC(D>G) mean D/U/G")
    for j in o:
        ch, rr, cc = j // 49, (j % 49) // 7, j % 7
        P(f"  {j:4d} ({ch:2d},{rr},{cc})  {a_du[j]:.3f} {a_dg[j]:.3f}   {D[:, j].astype(np.float32).mean():.3f} "
          f"{U[:, j].astype(np.float32).mean():.3f} {G[:, j].astype(np.float32).mean():.3f}")
(OUT / "conv_phase.txt").write_text("\n".join(lines), encoding="utf-8")
