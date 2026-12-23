"""usage: make_step.py SCRIPT_MODULE OUT.npz CALLS...   builds the network of an action table and checks it on recordings"""
import sys, importlib, numpy as np
sys.path.insert(0, "work")
from util import *
from places import samples
from layout2 import make_cells
from netbuild import build, run_code, A_RUN, A_JUMP
np.set_printoptions(linewidth=250, suppress=True, precision=2)
mod = importlib.import_module(sys.argv[1]); out = sys.argv[2]; calls = [int(c) for c in sys.argv[3:] if c.isdigit() and sys.argv[sys.argv.index(c) - 1] != "-v"]
data = samples(calls)
call, ep, s, code = data
s_end = float(getattr(mod, "S_END", np.floor(s.max())))
extra = mod.extra_cells(data) if hasattr(mod, "extra_cells") else ()
cells = make_cells(mod.JUMP_ZONES, s_end, data, extra=extra, verbose=(float(sys.argv[sys.argv.index("-v") + 1]) if "-v" in sys.argv else False))
stripes = getattr(mod, "STRIPES", (14, 13))
w = build(dict(np.load("base.npz")), cells, stripes=stripes)
np.savez(out, **w)
print("recorded decisions", len(s), "| last camera position", s_end, "| place cells", len(cells), "| stripes", stripes)
print("cells with radius at the floor 1.0:", sum(c["R"] <= 1.0 for c in cells), "| games per cell min/median:", min(c["games"] for c in cells), int(np.median([c["games"] for c in cells])))
q, h2 = run_code(w, code)
act = q.argmax(1)
want = np.array([A_JUMP if mod.zone_of(v) else A_RUN for v in s])
active = (h2[:, :len(cells)] > 0).sum(1)
bnd = np.array(sorted({v for z in mod.JUMP_ZONES for v in (z[0], z[1])}))
dist_b = np.abs(s[:, None] - bnd[None]).min(1)
bad = (act != want) & (s <= s_end)
print("no place cell active:", int((active == 0).sum()), "| actions used:", np.bincount(act, minlength=12).tolist())
print("action differs from the table:", int(bad.sum()), "| of them farther than 8 px from a zone edge:", int((bad & (dist_b > 8)).sum()))
far = np.flatnonzero(bad & (dist_b > 8))
for i in far[:40]:
    print(f"   call {call[i]} game {ep[i]:2d} s {s[i]:7.1f} want {want[i]} got {act[i]} active {active[i]} qJ {q[i,4]:.2f} qR {q[i,3]:.2f}")

# zone by zone: share of the recorded decisions inside each zone (3 px away from its edges) that get the table's action
print("zone check (inside, >3 px from the edges): zone, recorded decisions, share with the designed action")
edges = []
zs = []
pos = 0.0
for z in sorted(mod.JUMP_ZONES, key=lambda z: z[0]):
    a, b = z[0], z[1]
    o = z[3] if len(z) > 3 and isinstance(z[3], dict) else {}
    if a > pos: zs.append((pos, a, A_RUN))
    zs.append((a, min(b, s_end), -1 if o.get('skip') else (A_JUMP if o.get('label', 1) else A_RUN))); pos = b
if pos < s_end: zs.append((pos, s_end, A_RUN))
for a, b, lab_ in zs:
    m = (s >= a + 3) & (s < b - 3)
    if m.sum() == 0:
        print(f"   {a:6.0f}-{b:6.0f} {'JUMP' if lab_ == A_JUMP else 'run '}: no recorded decision inside"); continue
    if lab_ == -1:
        print(f"   {a:6.0f}-{b:6.0f} free: n {int(m.sum()):5d} A pressed in {(act[m] == A_JUMP).mean():.2f} of the recorded decisions"); continue
    ok = (act[m] == lab_).mean()
    flag = "   <-- CHECK" if ok < 0.9 else ""
    print(f"   {a:6.0f}-{b:6.0f} {'JUMP' if lab_ == A_JUMP else 'run '}: n {int(m.sum()):5d} ok {ok:.2f}{flag}")
