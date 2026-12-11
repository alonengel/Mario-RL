"""Which hidden units / conv features encode 'Mario descending' vs 'ascending'? vy from the sprite detector."""
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
w = dict(np.load(ROOT / "base.npz")); d = (w["9.weight"][1] - w["9.weight"][0]).astype(float)
Hs, Fs, vys, hs, dqs, acts = [], [], [], [], [], []
for call in (0, 1):
    t = dict(np.load(ROOT / "log" / "calls" / f"{call:03d}" / "trace.npz"))
    p = dict(np.load(ROOT / "work" / f"pos_{call:03d}.npz"))
    f = dict(np.load(ROOT / "work" / f"feat_{call:03d}.npz"))
    ep, b = t["episode"], p["bottom"]
    N = len(ep)
    vy = np.full(N, np.nan)
    for i in range(1, N):
        if ep[i] == ep[i - 1] and b[i] >= 0 and b[i - 1] >= 0:
            vy[i] = b[i] - b[i - 1]
    m = f["ok"]
    Hs.append(t["hidden"][m].astype(float)); Fs.append(f["feat"][m]); vys.append(vy[m]); hs.append(np.where(b >= 0, 72 - b, 99)[m])
    q = t["q"].astype(float); dqs.append((q[:, 1] - q[:, 0])[m]); acts.append(t["action"][m])
H = np.concatenate(Hs); F_ = np.concatenate(Fs).reshape(-1, 64, 7, 7); vy = np.concatenate(vys); h = np.concatenate(hs); dq = np.concatenate(dqs); a = np.concatenate(acts)
air = (h > 4) & (h < 30)
up = air & (vy <= -3); down = air & (vy >= 3); gnd = (h <= 2) & (np.abs(np.nan_to_num(vy, nan=99)) <= 1)
print(f"ascending n={up.sum()} mean dq {dq[up].mean():+.2f} J {a[up].mean():.2f} | descending n={down.sum()} mean dq {dq[down].mean():+.2f} J {a[down].mean():.2f} | ground n={gnd.sum()} J {a[gnd].mean():.2f}")
sc = (H[down].mean(0) - H[up].mean(0)) / (np.sqrt(0.5 * (H[down].var(0) + H[up].var(0))) + 0.1)
print("hidden units most 'descending' (vs ascending):")
for u in np.argsort(-sc)[:10]:
    print(f"  u{u:3d} d={d[u]:+.2f} down {H[down, u].mean():.2f} up {H[up, u].mean():.2f} ground {H[gnd, u].mean():.2f} score {sc[u]:+.2f}")
print("hidden units most 'ascending':")
for u in np.argsort(sc)[:6]:
    print(f"  u{u:3d} d={d[u]:+.2f} down {H[down, u].mean():.2f} up {H[up, u].mean():.2f} ground {H[gnd, u].mean():.2f} score {sc[u]:+.2f}")
Fd, Fu, Fg = F_[down].mean(0), F_[up].mean(0), F_[gnd].mean(0)
sd = np.sqrt(0.5 * (F_[down].var(0) + F_[up].var(0))) + 0.05
z = (Fd - Fu) / sd
print("conv features most 'descending':")
for k in np.argsort(-z.reshape(-1))[:10]:
    c, r, cc = np.unravel_index(k, (64, 7, 7))
    print(f"  ch{c:2d} r{r} c{cc}: down {Fd[c, r, cc]:.2f} up {Fu[c, r, cc]:.2f} ground {Fg[c, r, cc]:.2f} z {z[c, r, cc]:+.2f}")
