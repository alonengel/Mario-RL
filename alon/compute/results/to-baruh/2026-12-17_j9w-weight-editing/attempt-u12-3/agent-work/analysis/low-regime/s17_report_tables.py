"""Compact tables for REPORT.md: per-episode sub-situation counts, and every changed row with Qmax > 50 per edit
(compact 'ep:x old>new gap'), grouped by transition, plus x-range clustering. Also writes edits_changed_qmax50.txt."""
import numpy as np

from lr_common import HERE, NAMES, basic, regime

SHORT = ["noop", "R", "RA", "RB", "RAB", "A", "L", "LA", "LB", "LAB", "dn", "up"]
d = basic()
sub = np.load(HERE / "sub.npy", allow_pickle=False)
low = regime(d["qmax"]) == "low"
ep = d["ep"]
SUBS = ["pipe", "edge", "retreat-move", "death", "other"]
print("| ep | end | max_x | rows | low | pipe | edge | retreat-move | death | other |")
print("|---|---|---|---|---|---|---|---|---|---|")
for r in d["res"]["episodes"]:
    e = r["episode"]
    m = ep == e
    ml = m & low
    if ml.sum() == 0:
        continue
    print(f"| {e} | {r['end'].replace('time_limit', 'timeout')} | {r['max_x']} | {m.sum()} | {ml.sum()} | " + " | ".join(
        str(int(np.sum(ml & (sub == s)))) for s in SUBS) + " |")
print("| all | | | 13143 | %d | " % low.sum() + " | ".join(str(int(np.sum(low & (sub == s)))) for s in SUBS) + " |")

z = np.load(HERE / "edit_rows.npz")
rows, a0, reg = z["rows"], z["a0"], z["reg"]
hz = np.load(HERE / "hidden_exact.npz")
W9 = d["w"]["9.weight"].astype(np.float64)
b9 = d["w"]["9.bias"].astype(np.float64)
qb = hz["h"].astype(np.float64) @ W9.T + b9
x, epr, rnd = d["x"][rows], ep[rows], d["rnd"][rows]
lines = []
for k in ("E1a", "E1b", "E1c"):
    a1 = np.load(HERE / f"edit_{k}_argmax.npy")
    m = (a1 != a0) & (reg == "high")
    idx = np.flatnonzero(m)
    groups = {}
    for i in idx:
        groups.setdefault((a0[i], a1[i]), []).append(i)
    lines.append(f"\n{k}: {len(idx)} changed rows with Qmax > 50 (format ep:x gap; * = row was a random action in the game)")
    for (o, n_), ii in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        gaps = np.array([qb[i, o] - qb[i, n_] for i in ii])
        lines.append(f"  {SHORT[o]}>{SHORT[n_]} n={len(ii)} (old gap median {np.median(gaps):.2f}, max {gaps.max():.2f}): "
                     + " ".join(f"{epr[i]}:{x[i]}:{qb[i, o] - qb[i, n_]:.2f}{'*' if rnd[i] else ''}" for i in ii))
    xs = x[idx]
    bins = [(0, 200), (200, 440), (440, 600), (600, 700), (700, 900), (900, 3200)]
    lines.append("  by x range: " + " ".join(f"{a}-{b}:{int(np.sum((xs >= a) & (xs < b)))}" for a, b in bins))
txt = "\n".join(lines)
print(txt)
(HERE / "edits_changed_qmax50.txt").write_text(txt + "\n", encoding="utf-8")
