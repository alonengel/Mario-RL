"""Is there a hidden unit specific to the opening stretch (x 80..200), where the policy makes harmless-looking hops
that later make Mario arrive airborne at the G1 take-off? Compare unit activations at early-hop decisions with the
jump starts / A-holding ascents that must not change. Statistics only.
Usage: python work/analysis/enemies/hop_units.py"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from util import load_call, base  # noqa: E402

np.set_printoptions(precision=2, suppress=True, linewidth=200)
res, tr = load_call(0)
z = dict(np.load(HERE.parent / "state" / "state_000.npz"))
w = base()
W9 = w["9.weight"].astype(np.float64)
H = tr["hidden"].astype(np.float32)
xb = tr["x_before"]
ns = z["qmax"] >= 5
HA = np.isin(np.arange(12), [2, 4, 5, 7, 9])
greedyA = z["greedy_holds_A"]
early = ns & greedyA & (xb >= 80) & (xb < 200) & ~tr["random"] & (z["on_ground"] | z["landing"]) & (z["a_held_prev"] == 0)
keep_js = ns & greedyA & (xb >= 200) & (z["on_ground"] | z["landing"]) & (z["a_held_prev"] == 0)
keep_asc = ns & greedyA & (xb >= 200) & z["ascending"]
print("early hop starts", early.sum(), "| later jump starts", keep_js.sum(), "| later ascents with A", keep_asc.sum())
mu_e = H[early].mean(0)
q90_k = np.maximum(np.quantile(H[keep_js], 0.9, axis=0), np.quantile(H[keep_asc], 0.9, axis=0))
mean_k = np.maximum(H[keep_js].mean(0), H[keep_asc].mean(0))
score = mu_e - q90_k
print("units most specific to early hops (mean at early hops minus 90th pct at later jump starts/ascents):")
for u in np.argsort(-score)[:12]:
    frac = (H[early, u] > q90_k[u]).mean()
    print(f" unit {u:3d} early mean {mu_e[u]:6.2f} (frac above keep-q90 {frac:.2f}) | later js mean {H[keep_js,u].mean():6.2f} q90 {np.quantile(H[keep_js,u],.9):6.2f}"
          f" | later asc mean {H[keep_asc,u].mean():6.2f} q90 {np.quantile(H[keep_asc,u],.9):6.2f}"
          f" | A-push RAB-RB {W9[4,u]-W9[3,u]:+.3f}")
