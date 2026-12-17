"""Offline check of an edited net against the current net on traces 000-002 (exact rows, unique 4-picture stacks):
greedy changes by situation group, A-status changes, and per arrival at a pipe face (pipes 2-4) the action sequences
around the arrival (current -> edited). Usage: evaledit.py EDIT.npz [unit]"""
import hashlib
import sys
from collections import Counter

import numpy as np

from common import CUR, HAS_A, ME, SHORT, load_call, load_w, qh

wn = load_w(ME / sys.argv[1]) if not sys.argv[1].endswith(".npz") or "/" not in sys.argv[1] else load_w(sys.argv[1])
unit = int(sys.argv[2]) if len(sys.argv) > 2 else None
wc = load_w(CUR)
tot = Counter()
chg = Counter()
pairs = Counter()
seen = set()
arr_lines = []
for c in (0, 1, 2):
    d = load_call(c)
    T = np.load(ME / f"table_{c:03d}.npz")
    g = np.load(ME / f"groups_{c:03d}.npz")
    face, k, pre, pr = g["face"], g["k"], g["pre"], g["passrise"]
    h, scr = T["height"], T["scroll"]
    q0, _, _ = qh(wc, d["feat"])
    q1, h1, _ = qh(wn, d["feat"])
    a0, a1 = q0.argmax(1), q1.argmax(1)
    ep, st, x = d["episode"], d["step"], d["x_before"]
    for i in np.flatnonzero(d["exact"]):
        key = hashlib.md5(d["picture"][d["idx"][i]].tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        p = max(face[i], pr[i], pre[i])
        if face[i] > 0:
            n = f"T{min(k[i], 3)}" if k[i] <= 2 else ("S" if scr[i] == 0 and h[i] < 6 else ("RF" if scr[i] == 0 else "Fm"))
        elif pr[i] > 0:
            n = "PR" if h[i] >= 25 else "PRlow"
        elif pre[i] > 0:
            n = "AP"
        else:
            n = "normal" if q0[i].max() > 40 else "other"
        grp = f"{n}" + (f"_p{p}" if p else "")
        tot[grp] += 1
        if a0[i] != a1[i]:
            chg[grp] += 1
            pairs[(grp, SHORT[a0[i]], SHORT[a1[i]])] += 1
    # arrivals: sequences k=-2..4
    for i in np.flatnonzero((face > 0) & (k == 0)):
        rows = np.flatnonzero(ep == ep[i])
        j = np.searchsorted(rows, i)
        seq = []
        anych = False
        for q in range(max(0, j - 2), min(len(rows), j + 5)):
            r = rows[q]
            u = f"/u{h1[r, unit]:.1f}" if unit is not None else ""
            seq.append(f"{q - j}:{SHORT[a0[r]]}>{SHORT[a1[r]]}/h{h[r]:.0f}{u}")
            anych |= a0[r] != a1[r]
        if anych:
            arr_lines.append(f"  c{c} e{ep[i]} pipe {face[i]} st{st[i]}: " + " ".join(seq))
print("greedy changes by group (unique states): changed / total")
for grp in sorted(tot):
    print(f"  {grp:12s} {chg[grp]:5d} / {tot[grp]:5d}")
print("transitions (group, current -> edited): count")
for (grp, u, v), n in sorted(pairs.items(), key=lambda t: -t[1])[:40]:
    print(f"  {grp:12s} {u:4s} -> {v:4s} {n}")
print("arrivals with any change (k=-2..4, current>edited/height):")
print("\n".join(arr_lines[:60]))
