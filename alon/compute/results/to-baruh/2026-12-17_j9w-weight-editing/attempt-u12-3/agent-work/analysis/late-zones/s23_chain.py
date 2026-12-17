"""The 'cut -> air press -> landing with A held' chain. For every policy ground press (A free before, A-action now,
phase G) with recorded Qmax > 50 in calls 000 + 001, follow the jump until the first GROUND row after >= 1 airborne
row (max 25 rows): was it cut at decision 2 (non-A while rising)? Was there a fresh A press while airborne
afterwards? Was A held at the landing (the action of the last airborne row has A)? Counts per x zone."""
import numpy as np

from lz_common import HERE, ROOT, HAS_A, exact_hidden, load_trace

zones = [(0, 400, "start+1st Goomba"), (400, 700, "pipes 1-2"), (700, 950, "pipes 3-4"), (950, 1150, "pit 1"),
         (1150, 1300, "bricks"), (1300, 1450, "pit 2"), (1450, 2000, "after pit 2")]
tab = {z[2]: np.zeros(6, int) for z in zones}
for call in (0, 1):
    t, _ = load_trace(call)
    if call == 0:
        z = np.load(ROOT / "work/analysis/low-regime/hidden_exact.npz")
        rows, h, q = z["rows"], z["h"], z["q"]
        ph = np.load(ROOT / "work/analysis/jump-phase/labels.npz")["phase"]
    else:
        rows, h, q = exact_hidden(1)
        ph = np.load(HERE / "loc_001.npz")["phase"]
    pos_of = {r: j for j, r in enumerate(rows)}
    ep, act, rnd, x = t["episode"], t["action"], t["random"], t["x_before"]
    n = len(ep)
    for r in range(1, n - 2):
        if ep[r - 1] != ep[r] or rnd[r] or r not in pos_of or q[pos_of[r]].max() <= 50:
            continue
        if HAS_A[act[r - 1]] or not HAS_A[act[r]] or ph[r] != 0 or ph[r + 1] != 1 or ep[r + 1] != ep[r]:
            continue
        cut = not HAS_A[act[r + 1]]
        airpress = False
        land_held = None
        released = cut
        k = r + 1
        while k < min(n, r + 26) and ep[k] == ep[r]:
            if ph[k] == 0:
                land_held = bool(HAS_A[act[k - 1]])
                break
            if not HAS_A[act[k]]:
                released = True
            elif released and not HAS_A[act[k - 1]]:
                airpress = True
            k += 1
        if land_held is None:
            continue
        zn = [nm for a, b, nm in zones if a <= x[r] < b][0]
        v = tab[zn]
        v[0] += 1
        v[1] += cut
        v[2] += cut and airpress
        v[3] += cut and airpress and land_held
        v[4] += (not cut) and land_held
        v[5] += land_held
print("zone              presses  cut@2  cut+airpress  ...+landed A held | no-cut landed A held | all landed A held")
for nm, v in tab.items():
    print(f"{nm:18s} {v[0]:6d} {v[1]:6d} {v[2]:10d} {v[3]:14d}      | {v[4]:12d}         | {v[5]:6d}")
tot = sum(tab.values())
print(f"{'ALL':18s} {tot[0]:6d} {tot[1]:6d} {tot[2]:10d} {tot[3]:14d}      | {tot[4]:12d}         | {tot[5]:6d}")
