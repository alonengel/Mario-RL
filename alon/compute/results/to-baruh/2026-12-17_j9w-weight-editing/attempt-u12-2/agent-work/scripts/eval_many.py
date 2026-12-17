"""Run offline_eval on several edited networks: python eval_many.py REF.npz A.npz B.npz ..."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ref = sys.argv[1]
for f in sys.argv[2:]:
    print("=" * 20, f, flush=True)
    out = subprocess.run([sys.executable, str(HERE / "offline_eval.py"), f, "--ref", ref],
                         capture_output=True, text=True)
    print(out.stdout[-4000:], out.stderr[-2000:], flush=True)
