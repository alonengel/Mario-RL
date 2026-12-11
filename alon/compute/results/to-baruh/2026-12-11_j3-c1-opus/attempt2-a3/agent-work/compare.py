"""Per-episode max_x across calls, plus death-location clusters for the last call."""
import json, sys
from pathlib import Path
from collections import Counter
ROOT = Path(__file__).resolve().parent.parent
calls = sorted(int(p.name) for p in (ROOT / "log" / "calls").iterdir() if (p / "result.json").exists())
R = {c: json.loads((ROOT / "log" / "calls" / f"{c:03d}" / "result.json").read_text()) for c in calls}
print("ep  " + " ".join(f"c{c:03d}" for c in calls))
for e in range(30):
    print(f"{e:2d}  " + " ".join(f"{R[c]['episodes'][e]['max_x']:5d}{'F' if R[c]['episodes'][e]['end'] == 'flag' else ' '}"[:5].rjust(4) for c in calls))
print("mean " + " ".join(f"{R[c]['score']:7.1f}" for c in calls))
def cluster(x):
    for lo, hi, name in [(0, 330, "goomba1"), (330, 640, "pipes1-2"), (640, 740, "goomba p2-3"), (740, 912, "goomba p3-4"), (912, 1100, "pipe4-pit1"),
                         (1100, 1145, "pit1"), (1145, 1370, "bricks"), (1370, 1430, "pit2"), (1430, 1560, "trap1504"), (1560, 1700, "koopa"),
                         (1700, 1850, "blocks1780"), (1850, 2100, "goombas2000"), (2100, 2440, "stairs"), (2440, 2490, "pit3"), (2490, 3300, "end")]:
        if lo <= x < hi: return name
c = calls[-1]
print(f"\ndeath clusters in call {c}:", Counter(cluster(r["max_x"]) for r in R[c]["episodes"] if r["end"] != "flag").most_common())
