"""Renders the picture strips used in the report (calls gb15_show.py's code path for each entry).
Usage: python work/analysis/gap23b/gb15b_all.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS = [
    ("5", "0", "60", "73", "c5_e0_p1hop_wallhit", "7", "2", "20", "0", "84"),
    ("5", "0", "80", "88", "c5_e0_descent_F2", "9", "3", "20", "10", "70"),
    ("5", "19", "66", "83", "c5_e19_corner_LA", "9", "2", "20", "0", "84"),
    ("5", "20", "92", "106", "c5_e20_basejump_tophop_F2", "8", "2", "20", "0", "84"),
    ("5", "25", "60", "69", "c5_e25_mid_brakes_PRE", "10", "2", "20", "0", "84"),
    ("5", "8", "76", "88", "c5_e8_random_walkoff_F2", "7", "2", "20", "0", "84"),
    ("5", "2", "111", "123", "c5_e2_tophop_randomLA", "7", "2", "20", "0", "84"),
    ("5", "13", "68", "76", "c5_e13_braked_ok", "9", "2", "20", "0", "84"),
    ("5", "22", "95", "103", "c5_e22_topwalk_randomRA", "9", "2", "20", "0", "84"),
]
for j in JOBS:
    r = subprocess.run([sys.executable, str(HERE / "gb15_show.py"), *j], capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip())
