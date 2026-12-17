"""Upper bound for the release mechanism: an ORACLE unit that is 1 on exactly the LAND rows (0 elsewhere) with the same
release column shape (+c twin, -c A-action), c = 1.1634 (the LD column) and c = 3.0, on the rebuilt rows of call 000
and call 001. Reports how many A-held landings are released and whether the NEXT decision (first ground row, unit
silent there) chooses an A-action (= a fresh press, i.e. an immediate jump). Also the A-advantage at A-held LAND rows
(how strong a real detector would have to be). Offline only."""
import numpy as np
from ld_common import load, categories, positions, levels, HAS_A, PAIRS, HERE

lines = []


def out(s=""):
    lines.append(s)
    print(s)


TW = dict(PAIRS)
for call in (0, 1):
    d = load(hidden=True, call=call, features=False)
    C = categories(d)
    P = positions(d)
    Q0 = d["Q"]
    a0 = Q0.argmax(1)
    ep = d["ep"]
    li = np.flatnonzero(C["LAND"])
    li = li[(li + 1 < len(ep))]
    li = li[ep[li + 1] == ep[li]]
    held = li[HAS_A[a0[li]]]
    adv = np.array([Q0[i, a0[i]] - Q0[i, TW[a0[i]]] for i in held])
    out(f"\ncall {call:03d}: LAND rows {len(li)}, policy A-choice at LAND (A held into the touchdown) {len(held)}; "
        f"A-advantage there p25/p50/p75/p90 = {np.percentile(adv, [25, 50, 75, 90]).round(2).tolist()}")
    for reg_name, rm in (("LOW", d["reg"] == 0), ("MID", d["reg"] == 1), ("HIGH", d["reg"] == 2)):
        s = rm[held]
        if s.sum():
            out(f"   {reg_name}: n={int(s.sum())} A-adv median {np.median(adv[s]):.2f}")
    nxt = held + 1
    nextA0 = HAS_A[a0[nxt]]
    out(f"  next decision (first ground row) already chooses an A-action in {int(nextA0.sum())} of {len(held)} "
        f"(this is a fresh press only if the LAND decision released A)")
    for c in (1.1634, 3.0):
        released = adv < 2 * c
        out(f"  oracle h=1 at LAND, c={c}: released {int(released.sum())} of {len(held)} A-held landings; "
            f"of those, next decision presses A (unit silent there): {int(nextA0[released].sum())}")
    # zones of A-held landings
    x = d["x"]
    zones = [(0, 400), (400, 560), (560, 650), (650, 780), (780, 940), (940, 1200), (1200, 4000)]
    out("  A-held landings by x zone (n / median A-adv): " + " ".join(
        f"{a}-{b}:{int(((x[held] >= a) & (x[held] < b)).sum())}/"
        f"{np.median(adv[(x[held] >= a) & (x[held] < b)]) if ((x[held] >= a) & (x[held] < b)).any() else float('nan'):.1f}"
        for a, b in zones))
(HERE / "s22_oracle.txt").write_text("\n".join(lines), encoding="utf-8")
