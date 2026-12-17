"""Variant of the retreat definition: x <= final episode max - 12 AND the episode max already reached (runmax == epmax)."""
import numpy as np

from lr_common import HERE, basic, regime

d = basic()
sub = np.load(HERE / "sub.npy", allow_pickle=False)
low = regime(d["qmax"]) == "low"
retr = np.isin(sub, ["edge", "retreat-move"])
strict = (d["runmax"] == d["epmax"]) & (d["x"] <= d["epmax"] - 12)
print("low retreat rows (running-max definition):", int(np.sum(low & retr)))
print("  of which also retreat under the final-max definition:", int(np.sum(low & retr & strict)))
print("  retreat rows that occur before the episode max is reached (later escaped):", int(np.sum(low & retr & ~strict)),
      {int(e): int(np.sum(low & retr & ~strict & (d['ep'] == e))) for e in np.unique(d['ep'][low & retr & ~strict])})
tl = np.isin(d["ep"], [3, 4, 15, 24, 28])
print("low rows in the 5 time-limit episodes:", int(np.sum(low & tl)), "of", int(low.sum()))
print("edge rows in the 5 time-limit episodes:", int(np.sum(low & (sub == 'edge') & tl)), "of", int(np.sum(low & (sub == 'edge'))))
print("Qmax < 0 among low rows: %.2f" % np.mean(d["qmax"][low] < 0))
