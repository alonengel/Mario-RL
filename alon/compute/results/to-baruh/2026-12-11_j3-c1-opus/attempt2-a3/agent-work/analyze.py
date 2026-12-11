"""Summarize a scoring call: per-episode outcome, the decisions before each death/stall, and image montages.

usage: python work/analyze.py CALL [--tail N] [--png]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
call = int(sys.argv[1])
tail = int(sys.argv[sys.argv.index("--tail") + 1]) if "--tail" in sys.argv else 16
png = "--png" in sys.argv
folder = ROOT / "log" / "calls" / f"{call:03d}"
res = json.loads((folder / "result.json").read_text())
t = dict(np.load(folder / "trace.npz"))
ep, x, q, act, rnd = t["episode"], t["x_before"], t["q"].astype(np.float64), t["action"], t["random"]
dq = q[:, 1] - q[:, 0]
print(f"call {call} score {res['score']} median {res['median']} finished {res['finished_level']}")
print("rows", len(ep), "random fraction %.3f" % rnd.mean(), "jump fraction %.3f" % act.mean())
print("dq stats: mean %.3f std %.3f" % (dq.mean(), dq.std()))
outdir = ROOT / "work" / f"img{call:03d}"
if png:
    outdir.mkdir(exist_ok=True)
for r in res["episodes"]:
    e = r["episode"]
    idx = np.flatnonzero(ep == e)
    print(f"\n=== ep {e:2d} start_steps {r['start_steps']:2d} len {r['length']:4d} max_x {r['max_x']:4d} {r['end']}")
    if r["end"] == "flag":
        continue
    sel = idx[-tail:]
    line = []
    for i in sel:
        line.append(f"{x[i]}{'J' if act[i] else '_'}{'*' if rnd[i] else ''}({dq[i]:+.2f})")
    print("  " + " ".join(line))
    if png:
        from PIL import Image, ImageDraw
        pics = t["picture"][sel]
        n = len(pics)
        cols = 8
        rows_ = (n + cols - 1) // cols
        scale = 3
        W, H = 84 * scale, 84 * scale + 14
        canvas = Image.new("L", (cols * W, rows_ * H), 0)
        dr = ImageDraw.Draw(canvas)
        for k, i in enumerate(sel):
            im = Image.fromarray(t["picture"][i]).resize((84 * scale, 84 * scale), Image.NEAREST)
            cx, cy = (k % cols) * W, (k // cols) * H
            canvas.paste(im, (cx, cy + 14))
            dr.text((cx + 2, cy + 1), f"x{x[i]} {'J' if act[i] else '_'}{'*' if rnd[i] else ''} {dq[i]:+.2f}", fill=255)
        canvas.save(outdir / f"ep{e:02d}_{r['end']}_{r['max_x']}.png")
