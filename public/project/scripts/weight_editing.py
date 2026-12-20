"""Weight-space programming: build | random | final | reference | selfcheck (described in src/weight_editing/__init__.py). CPU only.
`--actions complex12` (any place, the same for every command of one attempt): all 12 button choices instead of 2."""
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]  # this file's name
# is also the package's name: the scripts folder must not be searched for it

if __name__ == "__main__":
    import action_set

    action_set.take_flag(sys.argv)  # before the game is imported
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        from weight_editing.build_packet import main
    elif cmd == "random":
        from weight_editing.random_control import main
    elif cmd == "final":
        from weight_editing.final_score import main
    elif cmd == "reference":
        from weight_editing.reference_networks import main
    elif cmd == "selfcheck":
        from weight_editing.selfcheck import main
    else:
        sys.exit(f"{__doc__}\nusage: weight_editing.py build|random|final|reference|selfcheck --help")
    sys.exit(main(sys.argv[2:]))
