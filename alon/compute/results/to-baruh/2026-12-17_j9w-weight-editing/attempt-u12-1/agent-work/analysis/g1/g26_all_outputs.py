"""Run the replay (g10) and the counterfactual chain (g21) for every candidate file in this folder and save the outputs
to work/analysis/g1/out_<name>.txt. Also verifies each file: float32, same keys and shapes as try1, protected arrays
bit-identical, and lists the entries that differ from try1.
Usage: python work/analysis/g1/g26_all_outputs.py"""
import subprocess
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from g1lib import try1, PROTECTED  # noqa: E402

PY = sys.executable
w0 = try1()
for f in sorted(HERE.glob("cand_*.npz")):
    name = f.stem[5:]
    with np.load(f) as z:
        w = {k: z[k] for k in z.files}
    assert set(w) == set(w0), f
    lines = [f"file {f.name}"]
    for k in w0:
        assert w[k].dtype == np.float32 and w[k].shape == w0[k].shape, (f, k)
        n = int((w[k] != w0[k]).sum())
        if k in PROTECTED:
            assert n == 0, (f, k)
        if n:
            lines.append(f"  {k}: {n} entries differ from try1")
    out = "\n".join(lines) + "\n\n"
    for script, extra in (("g10_replay.py", ["--list", "60"]), ("g21_chain.py", [])):
        r = subprocess.run([PY, str(HERE / script), str(f)] + extra, cwd=ROOT, capture_output=True, text=True)
        out += r.stdout + (r.stderr if r.returncode else "") + "\n"
    (HERE / f"out_{name}.txt").write_text(out, encoding="utf-8")
    print(f"wrote out_{name}.txt ({len(out)} chars)")
