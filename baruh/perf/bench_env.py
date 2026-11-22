"""Compare baseline_ddqn.env.make_env (torch resize) with the torch-free fast_env variants.

Runs all envs in LOCKSTEP in one process: same level, same reset seed, same random action sequence.
The NES emulator is deterministic, so every env sees the same raw frames and the observations differ
only by preprocessing. Each env.step is timed on its own, interleaved, so background load hits every
variant about equally (absolute steps/s are still load-dependent; compare the ratios).

    PYTHONPATH=public/project/src python baruh/perf/bench_env.py [--steps 1000] [--threads 0]

Reports per variant: agent steps/s (env.step only, preprocessing included), mean / max abs pixel diff
vs make_env over the stacked (4, 84, 84) uint8 obs, and the share of pixels that differ by > 8 levels.
Light: one process, ~3 envs x N steps (500 steps ~ 10-30 s depending on load).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "public" / "project" / "src"))  # baseline_ddqn, read-only

from fast_env import make_fast_env  # noqa: E402

TORCH_FREE = "torch" not in sys.modules  # fast_env must not have pulled torch in


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--level", default="1-1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0,
                   help="torch.set_num_threads for make_env's resize (0 = torch default)")
    a = p.parse_args()

    import torch  # only now, for the reference env

    from baseline_ddqn.env import make_env

    if a.threads:
        torch.set_num_threads(a.threads)
    print(f"fast_env imports torch: {not TORCH_FREE}   torch threads (make_env): {torch.get_num_threads()}")

    envs = {
        "make_env (torch)": make_env(a.level, seed=a.seed),
        "fast luma+area": make_fast_env(a.level, seed=a.seed, gray="luma", interp="area"),
        "fast cv2+area": make_fast_env(a.level, seed=a.seed, gray="cv2", interp="area"),
        "fast luma+linear": make_fast_env(a.level, seed=a.seed, gray="luma", interp="linear"),
    }
    ref_name = next(iter(envs))
    obs = {k: e.reset(seed=a.seed)[0] for k, e in envs.items()}
    for k, o in obs.items():
        assert o.shape == obs[ref_name].shape and o.dtype == obs[ref_name].dtype, (k, o.shape, o.dtype)
    print(f"obs shape/dtype: {obs[ref_name].shape} {obs[ref_name].dtype} (all variants equal)")

    rng = np.random.default_rng(a.seed)
    t = {k: 0.0 for k in envs}
    diff_sum = {k: 0.0 for k in envs}
    diff_max = {k: 0 for k in envs}
    big = {k: 0 for k in envs}
    n_px = 0
    desync = 0
    for _ in range(a.steps):
        action = int(rng.integers(2))
        done = {}
        for k, e in envs.items():
            t0 = time.perf_counter()
            obs[k], _, term, trunc, _ = e.step(action)
            t[k] += time.perf_counter() - t0
            done[k] = term or trunc
        if len(set(done.values())) > 1:
            desync += 1  # would mean the emulators diverged; should never happen
        ref = obs[ref_name].astype(np.int16)
        n_px += ref.size
        for k in envs:
            d = np.abs(obs[k].astype(np.int16) - ref)
            diff_sum[k] += float(d.sum())
            diff_max[k] = max(diff_max[k], int(d.max()))
            big[k] += int((d > 8).sum())
        if done[ref_name]:
            for k, e in envs.items():
                obs[k] = e.reset()[0]

    base_sps = a.steps / t[ref_name]
    print(f"\n{a.steps} lockstep agent steps, level {a.level}, seed {a.seed}  (desyncs: {desync})")
    print(f"{'variant':20s} {'steps/s':>8s} {'x ref':>6s} {'mean|d|':>8s} {'max|d|':>7s} {'>8 lvl':>7s}")
    for k in envs:
        sps = a.steps / t[k]
        print(f"{k:20s} {sps:8.0f} {sps / base_sps:6.2f} {diff_sum[k] / n_px:8.3f} {diff_max[k]:7d} "
              f"{100 * big[k] / n_px:6.2f}%")
    for e in envs.values():
        e.close()


if __name__ == "__main__":
    main()
