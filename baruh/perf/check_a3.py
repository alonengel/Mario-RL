"""A3 check: the new env pipeline vs the old one, lock-step, on 1-1 and 1-2 (perf experiment).

    $env:PYTHONPATH = "public/project/src"
    & $py baruh/perf/check_a3.py [--steps-1-1 400] [--steps-1-2 200] [--seed 0]

Three envs per level, stepped with the same random actions (seeded):
    old        gymnasium GrayscaleObservation + TorchResizeObservation + FrameStack (the pipeline
               before branch baruh/perf-a3-a7, rebuilt here from its parts)
    new torch  baseline_ddqn.env.make_env()                       (the default)
    new cv2    baseline_ddqn.env.make_env(resize_backend="cv2")   (separate config)
Reports, per level: frames compared, grayscale mismatches (env.luma_gray vs gymnasium's expression on
each step's raw RGB screen), obs mismatches old vs new torch (must be 0), the cv2 pixel difference
(mean / max |diff|, share > 8 levels), and per-step env time of each variant (interleaved, so load
hits all three alike). Single process; ~1 min.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np


def build_old(level: str):
    import gym_super_mario_bros
    from gymnasium.wrappers import FrameStackObservation, GrayscaleObservation
    from nes_py.wrappers import JoypadSpace

    from baseline_ddqn.env import ACTIONS, SkipFrame, TorchResizeObservation

    env = gym_super_mario_bros.make(f"SuperMarioBros-{level}-v0")
    env = SkipFrame(JoypadSpace(env, ACTIONS), skip=4)
    env = TorchResizeObservation(GrayscaleObservation(env, keep_dim=False), (84, 84))
    return FrameStackObservation(env, stack_size=4)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--steps-1-1", type=int, default=400)
    p.add_argument("--steps-1-2", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    import baseline_ddqn.env as E
    import torch

    print(f"baseline_ddqn.env from {E.__file__}")
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    w = np.array([0.2125, 0.7154, 0.0721])
    ok = True
    for level, steps in (("1-1", a.steps_1_1), ("1-2", a.steps_1_2)):
        envs = {"old": build_old(level), "new torch": E.make_env(level), "new cv2": E.make_env(level, resize_backend="cv2")}
        obs = {k: e.reset(seed=a.seed)[0] for k, e in envs.items()}
        rng = np.random.default_rng(a.seed)
        t = {k: 0.0 for k in envs}
        gray_bad = obs_bad = desync = 0
        diffs = []
        for _ in range(steps):
            act = int(rng.integers(2)) if rng.random() < 0.5 else 1  # mostly forward, so 1-2 gets explored
            res = {}
            for k, e in envs.items():
                t0 = time.perf_counter()
                res[k] = e.step(act)
                t[k] += time.perf_counter() - t0
            rgb = np.ascontiguousarray(envs["old"].unwrapped.screen)
            gray_bad += int(np.count_nonzero(E.luma_gray(rgb) != np.sum(np.multiply(rgb, w), axis=-1).astype(np.uint8)))
            o_old, o_new, o_cv2 = res["old"][0], res["new torch"][0], res["new cv2"][0]
            obs_bad += int(np.count_nonzero(o_old != o_new))
            diffs.append(np.abs(o_old[-1].astype(np.int16) - o_cv2[-1].astype(np.int16)))
            if len({(r[1], r[2], r[3]) for r in res.values()}) != 1:
                desync += 1
            if res["old"][2] or res["old"][3]:
                for e in envs.values():
                    e.reset()
        for e in envs.values():
            e.close()
        d = np.stack(diffs)
        print(f"\n[{level}] {steps} agent steps (= {steps} raw RGB screens, {steps} new 84x84 frames), desyncs {desync}")
        print(f"  grayscale luma table vs gymnasium expression: {gray_bad} mismatched pixels")
        print(f"  obs old vs new torch (4x84x84 per step): {obs_bad} mismatched pixels")
        print(f"  newest frame old (torch) vs new cv2: mean |diff| {d.mean():.3f}, max {d.max()}, "
              f"> 8 levels {100 * (d > 8).mean():.2f} %")
        print("  per-step env time (under whatever load is present): "
              + ", ".join(f"{k} {1e3 * v / steps:.2f} ms ({steps / v:.0f} steps/s)" for k, v in t.items()))
        ok &= gray_bad == 0 and obs_bad == 0 and desync == 0
    print("\nA3 identity check", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
