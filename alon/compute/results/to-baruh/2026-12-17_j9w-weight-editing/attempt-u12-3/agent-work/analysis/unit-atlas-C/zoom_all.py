"""Run zoom.py for a list of units (top rows). python zoom_all.py U1 U2 ..."""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
for u in sys.argv[1:]:
    subprocess.run([sys.executable, str(here / "zoom.py"), u, "top"], check=True)
