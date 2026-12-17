"""Route table over calls 1-5: run-up landing class (x and A state at the last touchdown before the pipe-2 crossing
jump) x outcome at the gap (X3 = got past x 740). Uses approach_all.npy (gb06) and trav (gb05).
Also lists the pipe-1-top hop games (a jump started on the pipe-1 top, feet 58-63, x 440-482) with their landing x.
Usage: python work/analysis/gap23b/gb10_route_table.py"""
import numpy as np
from gblib import HERE

A = list(np.load(HERE / "approach_all.npy", allow_pickle=True))


def cls(r):
    if "land_x" not in r:
        return None
    x, a = r["land_x"], r["land_A"]
    if x <= 530:
        b = "EARLY(<=530)"
    elif x <= 560:
        b = "MID(531-560)"
    elif x <= 582:
        b = "LATE(561-582)"
    else:
        b = "BASE(>=583)"
    return b + (" A!" if a else " A-")


tab = {}
for r in A:
    k = cls(r)
    if k is None:
        continue
    ok = r["out"] == "X3"
    tab.setdefault(k, {}).setdefault(r["call"], []).append((r["ep"], ok, r["route"], r["to_x"]))
order = ["EARLY(<=530) A-", "EARLY(<=530) A!", "MID(531-560) A-", "MID(531-560) A!", "LATE(561-582) A-", "LATE(561-582) A!",
         "BASE(>=583) A-", "BASE(>=583) A!"]
for k in order:
    if k not in tab:
        continue
    tot_ok = sum(ok for c in tab[k].values() for _, ok, _, _ in c)
    tot = sum(len(c) for c in tab[k].values())
    print(f"{k:18s}: passed {tot_ok}/{tot}")
    for c in sorted(tab[k]):
        print(f"   call {c}: " + " ".join(f"e{e}{'' if ok else '(D)'}[{rt.split(':')[0]}@{tx}]" for e, ok, rt, tx in tab[k][c]))
print()
print("pipe-1-top jumps (jump feet 58-63, x 440-482): call ep jump_x hold -> run-up landing x A, take-off x, route, out")
for r in A:
    if r.get("jump_ft", 0) >= 58 and r.get("jump_ft", 0) <= 63 and 440 <= r.get("jump_x", 0) <= 482:
        print(f"   c{r['call']} e{r['ep']:2d}: jump x{r['jump_x']} hold{r['jump_hold']} -> land x{r['land_x']} "
              f"A{'!' if r['land_A'] else '-'}, take-off x{r['to_x']}, {r['route']}, {r['out']}")
