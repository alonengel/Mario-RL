"""Distribution of candidate 'descending' units in the decisions an A-release edit would have to flip (descending,
greedy holds A) versus those it must not flip (ascending with A held and a small A margin; on-ground jump starts).
Usage: python work/analysis/enemies/desc_units.py U1,U2,..."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base  # noqa: E402

res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
H = tr["hidden"].astype(np.float32)
units = [int(u) for u in sys.argv[1].split(",")]
ns = z["qmax"] > 20
rel = z["mario_reliable"]
gA = z["greedy_holds_A"]
ap = z["a_pref"]
D = ns & rel & z["descending"] & gA
K = ns & rel & z["ascending"] & gA & (ap < 3)
K2 = ns & rel & z["ascending"] & gA
J = ns & rel & z["jump_start"]
G = ns & rel & z["on_ground"]
print("sets: D (desc, greedy A)", D.sum(), "| K (asc, greedy A, aPref<3)", K.sum(), "| K2 (asc, greedy A)", K2.sum(), "| J (jump starts)", J.sum(), "| G (ground)", G.sum())
for u in units:
    print(f"unit {u:3d}: " + " | ".join(f"{n} mean {H[m,u].mean():6.2f} q25 {np.quantile(H[m,u],.25):6.2f} q75 {np.quantile(H[m,u],.75):6.2f}"
                                        for n, m in (("D", D), ("K", K), ("K2", K2), ("J", J), ("G", G))))
# D aPref distribution
print("aPref in D: quantiles", np.round(np.quantile(ap[D], [.1, .25, .5, .75, .9]), 2))
print("aPref in K2: quantiles", np.round(np.quantile(ap[K2], [.1, .25, .5, .75, .9]), 2))
