"""Which units (active or dead) and which conv features separate the situations the handles need? (call 0, offline)

For several target/contrast pairs of decisions, the AUC (probability that a random target row has a larger value
than a random contrast row) of
  - every unit's Linear-7 PRE-activation (also for the 445 dead units, whose pre-activation is always < 0),
  - every conv feature (3136).
AUC 0.5 = no information, 1.0 / 0.0 = perfect separation (either direction).
Usage: python work/analysis/units/u08_detectors.py
Writes work/analysis/units/detectors.txt and detectors.npz (AUC arrays).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base  # noqa: E402

res, tr = load_call(0)
w = base()
C = np.load(HERE / "cache_000.npz")
rows = C["rows"]
pre = C["pre"]
feat = C["feat"]
G = np.load(HERE / "unit_groups.npz")
active = set(G["trained"].tolist())
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
E = dict(np.load(HERE / "enemies_000.npz"))
qmax = tr["q"].max(1)
ep, st = tr["episode"], tr["step"]
pos = {(int(e), int(s)): i for i, (e, s) in enumerate(zip(ep, st))}
n = len(qmax)


def shift(mask, k):
    """rows i such that row (ep, step - k) satisfies mask (i.e. mask happened k decisions ago)."""
    out = np.zeros(n, bool)
    for i in np.flatnonzero(mask):
        j = pos.get((int(ep[i]), int(st[i]) + k), -1)
        if j >= 0:
            out[j] = True
    return out


play = qmax >= 5
gnd, air = z["on_ground"], z["airborne"]
js = z["jump_start"]
early_asc = (shift(js, 1) | shift(js, 2) | shift(js, 3)) & air
land = z["landing"] | (gnd & shift(air, 1) & shift(air, 2))
just_landed = land | (shift(land, 1) & gnd)
settled = gnd & shift(gnd, 1) & shift(gnd, 2) & shift(gnd, 3) & ~just_landed
ea = np.nan_to_num(E["e_ahead_dcol"], nan=99)
ed = np.nan_to_num(np.abs(E["e_dcol"]), nan=99)
pairs = {
    "early ascent (any) vs settled ground (any)": (early_asc, settled),
    "ascending vs on ground (playing)": (z["ascending"] & play, gnd & play),
    "just landed vs settled ground (any)": (just_landed, settled),
    "just landed vs settled ground (stuck)": (just_landed & ~play, settled & ~play),
    "airborne vs on ground (stuck)": (air & ~play, gnd & ~play),
    "enemy ahead 5-20 cols vs none within 25 (playing, ground)": (play & gnd & (ea >= 5) & (ea <= 20), play & gnd & (ed > 25)),
    "stuck (q<5) vs playing": (~play, play),
    "blocked vs moving right (playing)": (z["blocked"] & play, play & (np.nan_to_num(z["dx_prev"], nan=0) > 0)),
    "ascending vs descending (playing)": (z["ascending"] & play, z["descending"] & play),
    "ascending vs descending (stuck)": (z["ascending"] & ~play, z["descending"] & ~play),
    "descending vs on ground (playing)": (z["descending"] & play, gnd & play),
    "left edge vs not left edge (stuck)": (z["at_left_edge"] & ~play, ~z["at_left_edge"] & ~play),
    "left edge & stuck vs all other rows": (z["at_left_edge"] & ~play, ~(z["at_left_edge"] & ~play)),
}
valid = np.zeros(n, bool)
valid[rows] = True


def auc(x, t, c):
    """AUC per column of x (m, k) for boolean masks t, c over the m rows."""
    xs = x[t | c]
    lab = t[t | c]
    r = np.argsort(np.argsort(xs, axis=0, kind="stable"), axis=0).astype(np.float64) + 1
    # average ties approximately: fine for continuous values; features with many zeros get rank ties -> use midranks
    out = np.zeros(x.shape[1])
    n1, n0 = lab.sum(), (~lab).sum()
    for k in range(x.shape[1]):
        v = xs[:, k]
        # midranks
        order = np.argsort(v, kind="stable")
        vs = v[order]
        ranks = np.empty(len(v))
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and vs[j + 1] == vs[i]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2 + 1
            i = j + 1
        out[k] = (ranks[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def auc_fast(x, t, c):
    """midrank AUC per column using sorting (vectorised over columns via unique per column is slow; use loop)."""
    sel = t | c
    xs = x[sel].astype(np.float64)
    lab = t[sel]
    n1, n0 = lab.sum(), (~lab).sum()
    out = np.zeros(xs.shape[1])
    for k in range(xs.shape[1]):
        v = xs[:, k]
        u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        cum = np.cumsum(cnt)
        mid = cum - (cnt - 1) / 2.0
        rk = mid[inv]
        out[k] = (rk[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


txt = []
P = txt.append
P("AUC > 0.5: the value is larger in the TARGET rows. Units: pre-activation (dead units included). 'act' = active unit.")
npz = {}
for name, (t_all, c_all) in pairs.items():
    t = t_all[rows]
    c = c_all[rows]
    P(f"\n### {name}: target {int(t.sum())} rows, contrast {int(c.sum())} rows (valid rows only)")
    if t.sum() < 5 or c.sum() < 5:
        P("  too few rows")
        continue
    a_u = auc_fast(pre, t, c)
    npz[f"unit_{name}"] = a_u
    best = np.argsort(-np.abs(a_u - 0.5))[:12]
    P("  units (AUC, mean pre target / contrast, fraction of target rows with pre > 0): " +
      "; ".join(f"{u}{'(act)' if u in active else '(dead)'} {a_u[u]:.3f} {pre[t, u].mean():+.2f}/{pre[c, u].mean():+.2f} "
                f"{(pre[t, u] > 0).mean():.0%}" for u in best))
    dead = np.array(sorted(set(range(512)) - active))
    bd = dead[np.argsort(-np.abs(a_u[dead] - 0.5))[:6]]
    P("  best dead units: " + "; ".join(f"{u} {a_u[u]:.3f} pre {pre[t, u].mean():+.2f}/{pre[c, u].mean():+.2f} "
                                         f"(max over all rows {pre[:, u].max():+.2f})" for u in bd))
    a_f = auc_fast(feat, t, c)
    npz[f"feat_{name}"] = a_f
    bf = np.argsort(-np.abs(a_f - 0.5))[:10]
    P("  conv features (channel, row, col) AUC mean target/contrast: " +
      "; ".join(f"c{f // 49} ({(f % 49) // 7},{f % 7}) {a_f[f]:.3f} {feat[t, f].astype(np.float32).mean():.2f}/"
                f"{feat[c, f].astype(np.float32).mean():.2f}" for f in bf))
(HERE / "detectors.txt").write_text("\n".join(txt), encoding="utf-8")
np.savez(HERE / "detectors.npz", **{k.replace(" ", "_"): v for k, v in npz.items()})
print("\n".join(txt))
