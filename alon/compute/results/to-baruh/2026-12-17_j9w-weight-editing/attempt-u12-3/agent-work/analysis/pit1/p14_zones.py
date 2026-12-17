"""Summarise the changed rows with Qmax > 50 of an evaluator output by level zone and A consequence.
python work/analysis/pit1/p14_zones.py work/analysis/pit1/e2_cand_A.txt"""
import re
import sys

ZONES = [(0, 200, "start 0-200"), (200, 400, "1st Goomba 200-400"), (400, 950, "pipes 400-950"),
         (950, 1160, "pit-1 950-1160"), (1160, 1500, "1160-1500 (bricks, pit 2)"), (1500, 9999, ">1500")]
pat = re.compile(r"c(\d) e\s*(\d+) x\s*(\d+) ph (\S) pA (\d)\s+(\S+)->(\S+)\s+gap\s+([\d.]+) Qmax\s+([\d.]+) \[(.+)\]")
tab = {}
n = 0
for line in open(sys.argv[1]):
    m = pat.search(line)
    if not m:
        continue
    call, ep, x, ph, pa, old, new, gap, qm, cat = m.groups()
    x = int(x)
    z = next(name for a, b, name in ZONES if a <= x < b)
    key = (call, z)
    tab.setdefault(key, {})
    tab[key][cat] = tab[key].get(cat, 0) + 1
    n += 1
print(f"{sys.argv[1]}: {n} changed rows with Qmax > 50")
for call in ("0", "1"):
    for a, b, z in ZONES:
        d = tab.get((call, z))
        if d:
            print(f"  call {call} {z:28s} total {sum(d.values()):3d}: " + ", ".join(f"{k} {v}" for k, v in sorted(d.items())))
