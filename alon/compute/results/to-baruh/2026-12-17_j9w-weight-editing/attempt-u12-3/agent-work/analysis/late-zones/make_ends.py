"""Driver: end-of-game montages (last 15 decisions) for the target games of call 001."""
import subprocess
import sys

from lz_common import HERE, TARGETS

for zone, eps in TARGETS.items():
    for e in eps:
        subprocess.run([sys.executable, str(HERE / "mont.py"), f"m_e{e}_end.png", "5", "1", f"{e}:-15:0",
                        "--rows", "14:84", "--k", "4"], check=True)
