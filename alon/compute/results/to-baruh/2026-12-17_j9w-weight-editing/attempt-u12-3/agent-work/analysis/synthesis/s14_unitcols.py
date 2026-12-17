"""Centred W9 columns (selected actions) and activation levels for the units in the synthesis unit map."""
import numpy as np
import evalx as E
from syn_common import NAMES

W9 = E.W9b
U = [349, 367, 322, 379, 432, 137, 463, 244, 335, 148, 446, 129, 382, 329, 122, 139, 15, 429, 153, 447, 89, 227, 70, 448, 230, 339, 20, 37, 132, 305, 17]
A = [4, 3, 2, 1, 5, 9, 0, 11]
print("unit | " + " ".join(f"{NAMES[a]:>6s}" for a in A) + " | mean | LOWmean HIGHmean  fireLOW fireHIGH")
for u in U:
    c = W9[:, u] - W9[:, u].mean()
    h = E.H[:, u]
    print(f"{u:4d} | " + " ".join(f"{c[a]:+6.2f}" for a in A) + f" | {W9[:, u].mean():+.3f} | {h[E.low].mean():6.1f} {h[E.high].mean():6.1f}  "
          f"{(h[E.low] > 0).mean():.2f} {(h[E.high] > 0).mean():.2f}")
