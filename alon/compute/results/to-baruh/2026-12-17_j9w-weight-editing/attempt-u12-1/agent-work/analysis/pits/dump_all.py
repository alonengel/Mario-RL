"""Write the x >= 940 dumps of every episode that reached x 950 in calls 0 and 1 to dumps_CALL.txt.
Usage: python dump_all.py"""
import subprocess
import sys
from pitlib import HERE, load

for call in (0, 1):
    res, tr, z = load(call)
    out = []
    for r in res["episodes"]:
        if r["max_x"] >= 950:
            p = subprocess.run([sys.executable, str(HERE / "dump.py"), str(call), str(r["episode"]), "940"],
                               capture_output=True, text=True)
            out.append(f"##### call {call} ep {r['episode']}\n" + p.stdout)
    (HERE / f"dumps_{call:03d}.txt").write_text("\n".join(out))
    print("wrote", HERE / f"dumps_{call:03d}.txt")
