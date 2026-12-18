import sys; sys.path.insert(0,'work')
import numpy as np
from edits import *
POINTS=[(16.5,0),(17,5),(20.25,5),(20.75,1),(23.0,1),(23.5,12),(25.5,12),(26,-3),(28,-3),(28.5,16),(30.5,16),(31,-3),(33,-3),(33.5,19),(35.5,19),(36,-3),(38,-3),(38.5,23)]
SP=[254,43,482,503,496,220,319,500,311,450,266,138,435,504,151,390,113,209]
w = load("log/steps/04/network.npz")
w, kinks = pwl_on_unit(w, SP, POINTS, src=349, action=4)
save(w, "work/try5.npz")
print([(a, round(b,1)) for a,b in kinks])
