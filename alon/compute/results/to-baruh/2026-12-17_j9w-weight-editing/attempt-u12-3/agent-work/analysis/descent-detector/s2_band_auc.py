"""Per-feature rank AUC of DOWN vs UP and DOWN vs GROUND, near the scroll column (screen x m 100..125), within
feet-row bands. Statistics only. Saves band_auc.npz and prints per-band and per-channel summaries -> s2_band_auc.txt."""
import numpy as np

from auclib import OUT, auc, load0

d, t = load0()
F, ph, y, m = d["feat"], d["phase"], d["y"], d["m"]

# sanity check of the vectorized AUC on 3 columns against brute force pairwise comparison
rng = np.random.default_rng(0)
A = F[rng.choice(len(F), 300, replace=False)][:, [0, 1188, 2615]]
B = F[rng.choice(len(F), 200, replace=False)][:, [0, 1188, 2615]]
bf = [((A[:, j][:, None] > B[:, j][None]).mean() + 0.5 * (A[:, j][:, None] == B[:, j][None]).mean()) for j in range(3)]
print("AUC check vectorized", np.round(auc(A, B), 6), "brute", np.round(bf, 6))

near = (m >= 100) & (m <= 125)
BANDS = [(16, 32), (32, 40), (40, 48), (48, 56), (56, 64), (64, 72), (72, 90)]
lines = []


def P(s=""):
    lines.append(s)
    print(s)


nb = len(BANDS)
A_DU = np.full((nb, 3136), np.nan)
A_DG = np.full((nb, 3136), np.nan)
cnt = np.zeros((nb, 3), int)
for i, (lo, hi) in enumerate(BANDS):
    b = near & (y >= lo) & (y < hi)
    D, U, G = F[b & (ph == 2)], F[b & (ph == 1)], F[b & (ph == 0)]
    cnt[i] = len(D), len(U), len(G)
    if len(D) >= 10 and len(U) >= 10:
        A_DU[i] = auc(D, U)
    if len(D) >= 10 and len(G) >= 15:
        A_DG[i] = auc(D, G)
# pooled near-scroll
Dp, Up, Gp = F[near & (ph == 2)], F[near & (ph == 1)], F[near & (ph == 0)]
pool_DU, pool_DG = auc(Dp, Up), auc(Dp, Gp)
np.savez(OUT / "band_auc.npz", A_DU=A_DU, A_DG=A_DG, cnt=cnt, bands=np.array(BANDS), pool_DU=pool_DU, pool_DG=pool_DG)

P("near-scroll (m 100..125) pooled: D %d U %d G %d; best AUC(D>U) %.3f worst %.3f; best AUC(D>G) %.3f worst %.3f" % (
    len(Dp), len(Up), len(Gp), pool_DU.max(), pool_DU.min(), pool_DG.max(), pool_DG.min()))
P("\nper band: counts D/U/G, best/worst AUC(D>U) [feature (ch,row,col)], best/worst AUC(D>G)")


def name(j):
    return f"{j:4d}(c{j // 49:2d},r{(j % 49) // 7},k{j % 7})"


for i, (lo, hi) in enumerate(BANDS):
    s = f" y[{lo:2d},{hi:2d}) D {cnt[i,0]:3d} U {cnt[i,1]:3d} G {cnt[i,2]:3d} |"
    if not np.isnan(A_DU[i]).all():
        a = A_DU[i]
        s += f" DU max {a.max():.3f} {name(a.argmax())} min {a.min():.3f} {name(a.argmin())} n>=.8: {(a>=.8).sum()} n<=.2: {(a<=.2).sum()} |"
    if not np.isnan(A_DG[i]).all():
        a = A_DG[i]
        s += f" DG max {a.max():.3f} {name(a.argmax())} min {a.min():.3f} {name(a.argmin())}"
    P(s)

# per channel: in each band (with DU computed), the best cell (max AUC) and the worst cell (min AUC)
ok = ~np.isnan(A_DU).all(1)
P("\nper channel, bands with D>=10 and U>=10: " + ", ".join(f"[{lo},{hi})" for (lo, hi), o in zip(BANDS, ok) if o))
P("channel score = min over these bands of the best-cell AUC(D>U) ('pos'), or of 1 - worst-cell AUC ('neg')")
Aok = A_DU[ok].reshape(ok.sum(), 64, 49)
best = Aok.max(2)        # (bands, 64)
bestcell = Aok.argmax(2)
worst = Aok.min(2)
worstcell = Aok.argmin(2)
score_pos = best.min(0)
score_neg = (1 - worst).min(0)
order = np.argsort(-np.maximum(score_pos, score_neg))
P(" ch  dir  score | per band best AUC @cell(r,k)")
for c in order[:24]:
    if score_pos[c] >= score_neg[c]:
        s = f" {c:2d}  D>U  {score_pos[c]:.3f} | " + "  ".join(
            f"{best[b, c]:.2f}@({bestcell[b, c] // 7},{bestcell[b, c] % 7})" for b in range(ok.sum()))
    else:
        s = f" {c:2d}  U>D  {score_neg[c]:.3f} | " + "  ".join(
            f"{worst[b, c]:.2f}@({worstcell[b, c] // 7},{worstcell[b, c] % 7})" for b in range(ok.sum()))
    P(s)
(OUT / "s2_band_auc.txt").write_text("\n".join(lines), encoding="utf-8")
