"""Compact listing of the montage rows (top / weak / regime-off) per unit, for quoting in the atlas."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
s1 = json.loads((HERE / "stats.json").read_text())
s2 = json.loads((HERE / "stats2.json").read_text())
UNITS = [446, 463, 322, 379, 93, 313, 480, 179, 427, 166, 132, 305, 230, 339, 20, 37, 189, 153, 228, 397, 421, 139]
for u in UNITS:
    a, b = s1[str(u)], s2[str(u)]
    top = " ".join(f"e{d['ep']}x{d['x']}:{d['h']:.1f}" for d in a["top_rows"])
    weak = " ".join(f"e{d['ep']}x{d['x']}:{d['h']:.1f}{'s' if d['stuck'] else ''}" for d in a["weak_rows"])
    off = " ".join(f"e{d['ep']}x{d['x']}(q{d['qmax']:.0f},v{d['v3']:.0f})" for d in b.get("dom_off_rows", []))
    print(f"{u}: TOP {top}\n     WEAK {weak}\n     OFF({b['dom']}) {off}")
