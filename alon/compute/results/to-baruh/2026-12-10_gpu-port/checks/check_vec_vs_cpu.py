"""NesleVecEnv (GPU game, HIP build) against the CPU pipeline (baseline_ddqn.env.make_env): same level and
actions; compares observations, rewards, x position and episode ends step by step.

Baruh's public/project/gpu-env/check/vec_vs_cpu.py (branch baruh/gpu-env, 0e6d32a) with its two hard-coded
paths replaced by arguments, and with more action seeds and both action sets. The comparison itself is his.

usage: python check_vec_vs_cpu.py <state dir> <action set: right2|simple7> <steps> <seed,seed,...> <level,level,...>
"""
import os
import sys

state_dir, action_set_name, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
seeds = [int(s) for s in sys.argv[4].split(",")]
levels = sys.argv[5].split(",")
os.environ["MARIO_ACTIONS"] = action_set_name

import numpy as np  # noqa: E402
from baseline_ddqn.env import ACTIONS, make_env  # noqa: E402
from gpu_env.nesle_vec import NesleVecEnv  # noqa: E402

print(f"action set {action_set_name}: {len(ACTIONS)} actions; {steps} steps per run; seeds {seeds}", flush=True)
bad_runs = []
for lv in levels:
    for seed in seeds:
        v = NesleVecEnv([lv], 1, ACTIONS, state_dir)
        o_g = v.reset()
        e = make_env(lv)
        o_c, _ = e.reset(seed=0)
        rng = np.random.default_rng(seed)
        acts = rng.integers(len(ACTIONS), size=steps)
        eq0 = np.array_equal(o_g[0], np.asarray(o_c))
        diffs, R, t, first_bad, ended = [], [0.0, 0.0], 0, None, None
        for t, a in enumerate(acts, 1):
            og, rg, dg, ig = v.step(np.array([a]))
            oc, rc, te, tr, ic = e.step(int(a))
            R[0] += float(rg[0])
            R[1] += float(rc)
            if (abs(rg[0] - rc) > 1e-6 or ig[0]["x_pos"] != ic["x_pos"]) and first_bad is None:
                first_bad = (t, float(rg[0]), float(rc), ig[0]["x_pos"], ic["x_pos"])
            if dg[0] or te or tr:
                ended = (t, bool(dg[0]), bool(te or tr))
                break
            d = np.abs(og[0].astype(int) - np.asarray(oc).astype(int))
            diffs.append((d > 0).mean())
        end_txt = "no episode end" if ended is None else f"ended at step {ended[0]} (GPU done={ended[1]}, CPU done={ended[2]})"
        ok = first_bad is None and (ended is None or ended[1] == ended[2])
        print(f"{lv} seed {seed}: {'SAME' if ok else 'DIFFERENT'} reward and x over {t} steps; {end_txt}; "
              f"return GPU {R[0]:.1f} CPU {R[1]:.1f}; first reward/x mismatch (step, r_gpu, r_cpu, x_gpu, x_cpu): {first_bad}", flush=True)
        if diffs:
            print(f"   start obs equal: {eq0}; share of pixels differing: mean {np.mean(diffs) * 100:.3f}%, "
                  f"worst step {max(diffs) * 100:.3f}%; steps with any pixel diff: {sum(x > 0 for x in diffs)}/{len(diffs)}", flush=True)
        if not ok:
            bad_runs.append((lv, seed))
        e.close()
        v.close()
print("runs with a reward/x/end difference:", bad_runs if bad_runs else "none")
