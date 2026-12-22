import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
a, b = sys.argv[1], sys.argv[2]; eps = [int(e) for e in sys.argv[3].split(",")]
ta, ra = load(a); tb, rb = load(b)
La = labels(ta); Lb = labels(tb)
A = [2,4,5,7,9]; NA=[0,1,3,6,8,10,11]
for e in eps:
    ia = np.flatnonzero(ta["episode"]==e); ib = np.flatnonzero(tb["episode"]==e)
    n = min(len(ia), len(ib)); k = 0
    while k < n and ta["action"][ia[k]] == tb["action"][ib[k]] and ta["x_before"][ia[k]] == tb["x_before"][ib[k]]: k += 1
    if k >= n: print(f"ep{e}: identical for {n} decisions"); continue
    i, j = ia[k], ib[k]
    qa = ta["q"][i]; qb = tb["q"][j]
    print(f"ep{e}: first difference at decision {k}, x={ta['x_before'][i]}, Mario row {La['mr'][i]} dr={La['dr'][i]:+d} {'ground' if La['ground'][i] else 'air'}: {a}: {ACT[ta['action'][i]]}{'*' if ta['random'][i] else ''} (mA {qa[A].max()-qa[NA].max():+.2f}) -> {b}: {ACT[tb['action'][j]]}{'*' if tb['random'][j] else ''} (mA {qb[A].max()-qb[NA].max():+.2f}); h37={ta['hidden'][i,37]:.1f}   [{ra['episodes'][e]['max_x']} -> {rb['episodes'][e]['max_x']}]")
    s = lambda t, L, idx: " ".join(f"{t['x_before'][m]}:{ACT[t['action'][m]]}{'*' if t['random'][m] else ''}@{L['mr'][m]}" for m in idx)
    print(f"     {a}: {s(ta, La, ia[max(0,k-3):k+10])}")
    print(f"     {b}: {s(tb, Lb, ib[max(0,k-3):k+10])}")
