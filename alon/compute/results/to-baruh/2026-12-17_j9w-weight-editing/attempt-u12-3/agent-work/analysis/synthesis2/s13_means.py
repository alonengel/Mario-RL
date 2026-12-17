"""Conditional outcome means of call 001 used for rough expected-gain bookkeeping (statistics only)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
res = json.loads((ROOT / "log/calls/001/result.json").read_text())
mx = np.array([e["max_x"] for e in res["episodes"]])
out = [f"call 001 mean {mx.mean():.1f} SD {mx.std(ddof=1):.1f}"]
for thr, name in ((345, "past 1st Goomba"), (600, "past pipe 2"), (730, "past pipe 3"), (905, "past pipe 4"),
                  (1140, "past pit 1"), (1280, "past bricks"), (1440, "past pit 2")):
    s = mx > thr
    out.append(f"  {name:16s} n {int(s.sum()):2d}  mean max x {mx[s].mean():7.1f}")
txt = "\n".join(out)
print(txt)
(Path(__file__).resolve().parent / "s13_means.txt").write_text(txt, encoding="utf-8")
