"""Checks for PPO's --train-levels (several training levels; a minute or two on CPU).

    python public/project/src/multilevel_selfcheck.py [--out DIR] [--skip-runs]   (as a file)
    python -m multilevel_selfcheck                                                  (from public/project/src)

1. arguments: --train-levels accepts world-stage pairs (worlds 1-8, stages 1-4) and refuses
   anything else; env i gets entry i mod len; without it every env plays --level.
2. resume hash: the default args leave the resume config hash as it was before --train-levels;
   with it set, it is part of the hash.
3. envs: with --train-levels 1-1,1-2 the two training envs report world 1 stage 1 and world 1
   stage 2 in their step infos (gym-super-mario-bros' own RAM readout), and without it both
   report 1-1.
4. PPO run (tiny, CPU, DummyVecEnv): --train-levels 1-1,2-1 trains and finishes; summary.json
   records config.env.train_env_levels next to config.env.id (the --level that evaluation uses);
   a default run's summary has no train_env_levels.
Writes only under --out (default MARIO_OUT; else a temporary folder that is removed at the end).
Bit-identity of default runs with main and kill/resume equality with the flag are checked with
public/project/scripts/resume_check.py (--extra "--train-levels 1-1,2-1") and paired short runs.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):  # run as a file: put public/project/src on the import path
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

COMMON = ["--total-steps", "256", "--n-envs", "2", "--n-steps", "64", "--batch-size", "64", "--n-epochs", "1",
          "--vec-env", "dummy", "--eval-every", "128", "--eval-episodes", "1", "--eval-max-steps", "40",
          "--print-every", "0", "--device", "cpu", "--seed", "1"]


def check_args() -> dict:
    from ppo_sb3 import train as ptrain

    a = ptrain.parse_args(["--out", "y", "--n-envs", "8", "--train-levels", "1-1, 2-1,3-1,4-1"])
    assert a.train_levels == "1-1,2-1,3-1,4-1"
    assert ptrain.train_env_levels(a) == ["1-1", "2-1", "3-1", "4-1"] * 2
    b = ptrain.parse_args(["--out", "y", "--n-envs", "3", "--level", "1-2"])
    assert b.train_levels is None and ptrain.train_env_levels(b) == ["1-2"] * 3
    refused = 0
    for bad in ("9-1", "1-5", "1-1,x", "11", ""):
        try:
            ptrain.parse_args(["--out", "y", "--train-levels", bad])
        except SystemExit:
            refused += 1
    assert refused == 5, refused
    return {"refused_bad_values": refused}


def check_hash() -> dict:
    from mario_common.snapshot import config_hash, trajectory_config
    from ppo_sb3 import train as ptrain

    d = ptrain.parse_args(["--out", "y", *COMMON])
    old = {k: v for k, v in vars(d).items() if k not in ptrain.NOVELTY_DEFAULTS}
    assert config_hash(trajectory_config(d, ptrain.HASH_EXCLUDE + ptrain.novelty_hash_exclude(d))) == \
        config_hash(trajectory_config(argparse.Namespace(**old), ptrain.HASH_EXCLUDE))
    e = ptrain.parse_args(["--out", "y", *COMMON, "--train-levels", "1-1,2-1"])
    assert "train_levels" in trajectory_config(e, ptrain.HASH_EXCLUDE + ptrain.novelty_hash_exclude(e))
    return {"default_resume_hash_unchanged": True}


def check_envs() -> dict:
    from ppo_sb3 import train as ptrain

    seen = {}
    for name, extra in (("default", []), ("two_levels", ["--train-levels", "1-1,1-2"])):
        a = ptrain.parse_args(["--out", "y", *COMMON, *extra])
        venv = ptrain.build_vec_env(a)
        venv.reset()
        for _ in range(3):
            _, _, _, infos = venv.step(np.array([1, 1]))
        seen[name] = [f"{int(i['world'])}-{int(i['stage'])}" for i in infos]
        venv.close()
    assert seen == {"default": ["1-1", "1-1"], "two_levels": ["1-1", "1-2"]}, seen
    return seen


def check_ppo_run(out: Path) -> dict:
    from ppo_sb3 import train as ptrain

    run = out / "ppo_multilevel"
    assert ptrain.main(["--out", str(run), *COMMON, "--train-levels", "1-1,2-1"]) == 0
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    assert s["status"] == "finished", s["status"]
    assert s["config"]["env"]["train_env_levels"] == ["1-1", "2-1"], s["config"]["env"]
    # evaluation is built from --level (ppo_sb3.train: make_shaped_env(level=a.level)); config.env.id names it
    assert s["config"]["env"]["id"] == "SuperMarioBros-1-1-v0" and s["config"]["run"]["train_levels"] == "1-1,2-1"
    d = ptrain.main(["--out", str(out / "ppo_default"), *COMMON])
    assert d == 0
    sd = json.loads((out / "ppo_default" / "summary.json").read_text(encoding="utf-8"))
    assert "train_env_levels" not in sd["config"]["env"]
    return {"train_env_levels": s["config"]["env"]["train_env_levels"], "eval_env": s["config"]["env"]["id"]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.environ.get("MARIO_OUT"))
    p.add_argument("--skip-runs", action="store_true", help="only checks 1-3")
    a = p.parse_args(argv)
    tmp = a.out is None
    out = Path(a.out or tempfile.mkdtemp(prefix="multilevel_selfcheck_")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    try:
        for name, fn in (("args", check_args), ("hash", check_hash), ("envs", check_envs)):
            results[name] = fn()
            print(f"[multilevel_selfcheck] {name}: OK {results[name]}", flush=True)
        if not a.skip_runs:
            results["ppo_run"] = check_ppo_run(out)
            print(f"[multilevel_selfcheck] ppo_run: OK {results['ppo_run']}", flush=True)
        (out / "multilevel_selfcheck.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
        print("[multilevel_selfcheck] ALL OK", flush=True)
    finally:
        if tmp:
            shutil.rmtree(out, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
