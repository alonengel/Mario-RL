"""Runs the other areas' replay tools (print-only ones) on this area's candidates with REF = work/try4.npz, writing their
stdout into this area (python -B: no bytecode files are written into the other areas):
  landing/la_replay.py CAND REF      (calls 0-4: take-off delays, K1-K3 cuts, F2 releases, pivots, apex brakes)
  gap23/g20_replay.py CAND REF       (pipe-2 apex brakes, calls 0-3)
  pairs/r01_replay.py CAND REF --brief  (pair arrivals and step-1/2 pivots, calls 0-3)
  late/l30_replay.py CAND REF        (late pivots: mid-block k1/k2/k3, pit-2 edges, 1518, 1792; calls 0-1)
Usage: python work/analysis/pair2/q16_other_replays.py CAND_NAME [CAND_NAME ...]   (names without .npz)"""
import subprocess
import sys

from q00_lib import HERE, ROOT

PY = sys.executable
TOOLS = [("la", "work/analysis/landing/la_replay.py", []), ("g20", "work/analysis/gap23/g20_replay.py", []),
         ("r01", "work/analysis/pairs/r01_replay.py", ["--brief"]), ("l30", "work/analysis/late/l30_replay.py", [])]
for name in sys.argv[1:]:
    cand = f"work/analysis/pair2/{name}.npz"
    for tag, tool, extra in TOOLS:
        out = HERE / f"{tag}_{name}.txt"
        with open(out, "w", encoding="utf-8") as f:
            r = subprocess.run([PY, "-B", tool, cand, "work/try4.npz"] + extra, cwd=ROOT, stdout=f,
                               stderr=subprocess.STDOUT)
        print(f"{tag} {name}: exit {r.returncode} -> {out.name}")
