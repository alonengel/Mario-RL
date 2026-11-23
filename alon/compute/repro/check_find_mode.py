"""Does importing each entry module set MIOPEN_FIND_MODE (via mario_common) before any GPU work?
usage: python check_find_mode.py <public/project/src>
"""
import importlib
import os
import sys

sys.path.insert(0, sys.argv[1])
os.environ.pop("MIOPEN_FIND_MODE", None)
for mod in ("baseline_ddqn.train", "ppo_sb3.train", "generalization.evaluate_levels", "baseline_ddqn.evaluate_baselines"):
    os.environ.pop("MIOPEN_FIND_MODE", None)
    for name in [m for m in sys.modules if m.split(".")[0] in ("mario_common", "baseline_ddqn", "ppo_sb3", "generalization")]:
        del sys.modules[name]
    try:
        importlib.import_module(mod)
        print(f"{mod}: MIOPEN_FIND_MODE={os.environ.get('MIOPEN_FIND_MODE')}", flush=True)
    except ImportError as e:
        print(f"{mod}: not importable ({e})", flush=True)
