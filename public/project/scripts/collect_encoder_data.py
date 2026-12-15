"""Collect the dataset of the frozen state encoders (stage 7, B2; state_encoder.data has the fixed mix).

    python public/project/scripts/collect_encoder_data.py --runs <runs folder> --out <b2-data> [--workers 10]

Writes <out>/1-1/ (50,000 transitions: training + validation) and <out>/1-2/ (5,000: measurement only).
A local tool, not a node job: it starts worker processes (one stream each).
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import action_set  # noqa: E402

if __name__ == "__main__":   # --actions NAME, before the game is imported (action_set.py)
    action_set.take_flag(sys.argv)

from state_encoder.data import collect_stream, save_dataset, streams  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="the runs folder the policies' checkpoints are relative to")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--policies", nargs=5, default=None, metavar="PATH",
                   help="5 checkpoints relative to --runs instead of PRIMARY_POLICIES (needed with --actions)")
    a = p.parse_args()
    specs = {d: streams(d, a.runs, a.policies) for d in ("1-1", "1-2")}
    missing = [s["checkpoint"] for s in specs["1-1"] if s["checkpoint"] and not Path(s["checkpoint"]).is_file()]
    if missing:
        p.error(f"checkpoints not found: {missing}")
    with mp.get_context("spawn").Pool(a.workers) as pool:
        jobs = {d: [pool.apply_async(collect_stream, (s,)) for s in sp] for d, sp in specs.items()}
        for d, rs in jobs.items():
            meta = save_dataset(Path(a.out) / d, [r.get() for r in rs])
            print(d, json.dumps(meta, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
