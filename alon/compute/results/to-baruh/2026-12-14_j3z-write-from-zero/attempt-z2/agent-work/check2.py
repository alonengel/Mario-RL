"""Check that a built network computes the rules of its design module.
usage: python work/check2.py design2 work/try2.npz [trace calls ...]
(1) recorded maps of earlier calls, (2) made-up maps.  Compares the network's action AND which rule units fire
with the boolean reference `ref()` of the design module."""
import importlib
import sys

import numpy as np
import torch

sys.path.insert(0, "work")
sys.path.insert(0, ".")
from mario_tool import forward
from netlib import stacks_from_trace
from check1 import synthetic

design = importlib.import_module(sys.argv[1])
path = sys.argv[2]
calls = sys.argv[3:] or ["000", "001"]
w = dict(np.load(path))
units = np.load(path.replace(".npz", "_units.npy"), allow_pickle=True)
labels = np.array([u[0] for u in units])
names = sorted(set(labels))
tw = {k: torch.from_numpy(v) for k, v in w.items()}


def run(stacks, tag):
    with torch.no_grad():
        q, h = forward(tw, torch.from_numpy(stacks.astype(np.uint8)))
    a = (q[:, 1] > q[:, 0]).numpy()
    h = h.numpy()[:, :len(units)]
    fired = {nm: (h[:, labels == nm] > 0).any(axis=1) for nm in names}
    refs = [design.ref(s) for s in stacks]
    bad = 0
    for nm in names:
        want = np.array([r[nm] for r in refs])
        d = int((want != fired[nm]).sum())
        bad += d
        print(f"  {tag:14s} rule {nm:9s}: fires {int(want.sum()):6d}  disagree {d}")
    act_of = getattr(design, 'action', lambda r: any(r.values()))
    want_a = np.array([act_of(r) for r in refs])
    print(f"  {tag:14s} ACTION: A in {int(want_a.sum())} of {len(a)}, disagree {int((want_a != a).sum())}")
    return bad + int((want_a != a).sum()), a, refs


total = 0
for call in calls:
    idx, stacks, t = stacks_from_trace(f"log/calls/{call}/trace.npz")
    b, a, refs = run(stacks, "call " + call)
    total += b
rng = np.random.default_rng(1)
for big in (False, True):
    syn = synthetic(rng, 30000, big)
    b, a, refs = run(syn, f"made-up big={big}")
    total += b
print("TOTAL DISAGREEMENTS", total)
