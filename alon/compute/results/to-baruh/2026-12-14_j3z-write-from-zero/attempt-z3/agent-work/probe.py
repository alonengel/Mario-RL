"""A probe, not a candidate: the network of step 5 plus one unit that presses A at EVERY landing observation
(Mario fell during the last decision and now has solid under him). Scored once as a trial to measure, from the
trace, at which kinds of landing a press at the landing observation already starts a jump (statistics about the
game; nothing is fitted to it)."""
import json
import sys

from build5 import build

net = build()
net.hidden("probe", [("sF", 1.0), ("sG", 1.0)], -1.0)     # F >= 1 and G = 1
net.out("probe", q1=10.0)
out = "work/probe.npz"
w = net.save(out)
json.dump({"hidden": list(net.h)}, open(out.replace(".npz", ".names.json"), "w"))
print("saved", out, "hidden units", len(net.h))
