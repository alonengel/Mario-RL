"""Overview: which games of calls 0-3 crossed pit 2 (x > 1424) and how far they got; state-table keys.
Usage: python work/analysis/pairs/a00_overview.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from util import load_call  # noqa: E402

for call in range(4):
    res, tr = load_call(call)
    z = dict(np.load(ROOT / "work" / "analysis" / "state" / f"state_{call:03d}.npz"))
    if call == 0:
        print("state keys:", sorted(z.keys()))
        print("trace keys:", sorted(tr.keys()), {k: (v.shape, v.dtype) for k, v in tr.items()})
    eps = res["episodes"]
    far = [(e["episode"], e["max_x"], e["length"], e["start_steps"]) for e in eps if e["max_x"] > 1424]
    print(f"call {call}: score {res['score']}, games beyond pit 2: {far}")
    mid = [(e["episode"], e["max_x"]) for e in eps if 760 < e["max_x"] <= 900]
    print(f"   games ending in x 760-900: {mid}")
