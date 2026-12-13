"""Start states built from scratch: NesleVecEnv (GPU) against the CPU pipeline (make_env), step by step.

make_states() writes into a new, empty temp folder, so nothing cached is reused (Alon's point, 2026-12-10). Then,
per level and action seed, both games play the same random actions; a run is SAME when reward, x and the episode
end match at every step. Comparison as in vec_vs_cpu.py / Alon's check_vec_vs_cpu.py.

usage: python states_from_scratch.py [levels=1-1,1-3,4-2,6-4] [seeds=11,12,13] [steps=400] [actions=right2]
"""
import os
import sys
import tempfile
from pathlib import Path

levels = (sys.argv[1] if len(sys.argv) > 1 else "1-1,1-3,4-2,6-4").split(",")
seeds = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "11,12,13").split(",")]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
os.environ["MARIO_ACTIONS"] = sys.argv[4] if len(sys.argv) > 4 else "right2"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402,F401  (loads the GPU runtime before NeSLE)
from baseline_ddqn.env import ACTIONS, make_env  # noqa: E402
from gpu_env.nesle_vec import NesleVecEnv, make_states  # noqa: E402

state_dir = tempfile.mkdtemp(prefix="nesle_states_")
make_states(levels, state_dir)
print(f"{os.environ['MARIO_ACTIONS']}: {len(ACTIONS)} actions; {steps} steps; seeds {seeds}; states built in {state_dir}")
bad = []
for lv in levels:
    for seed in seeds:
        v = NesleVecEnv([lv], 1, ACTIONS, state_dir)
        o_g = v.reset()
        e = make_env(lv)
        o_c, _ = e.reset(seed=0)
        acts = np.random.default_rng(seed).integers(len(ACTIONS), size=steps)
        R, first_bad, ended, t, diffs = [0.0, 0.0], None, None, 0, []
        for t, a in enumerate(acts, 1):
            og, rg, dg, ig = v.step(np.array([a]))
            oc, rc, te, tr, ic = e.step(int(a))
            R[0] += float(rg[0])
            R[1] += float(rc)
            if first_bad is None and (abs(rg[0] - rc) > 1e-6 or ig[0]["x_pos"] != ic["x_pos"]):
                first_bad = (t, float(rg[0]), float(rc), ig[0]["x_pos"], ic["x_pos"])
            if dg[0] or te or tr:
                ended = (t, bool(dg[0]), bool(te or tr))
                break
            diffs.append((og[0] != np.asarray(oc)).mean())
        ok = first_bad is None and (ended is None or ended[1] == ended[2])
        print(f"{lv} seed {seed}: {'SAME' if ok else 'DIFFERENT'} over {t} steps; end {ended} (step, GPU, CPU); "
              f"return GPU {R[0]:.1f} CPU {R[1]:.1f}; first mismatch (step, r_gpu, r_cpu, x_gpu, x_cpu) {first_bad}; "
              f"start obs equal {np.array_equal(o_g[0], np.asarray(o_c))}; pixels differing {np.mean(diffs) * 100:.2f}%",
              flush=True)
        if not ok:
            bad.append((lv, seed))
        e.close()
        v.close()
print("runs with a reward/x/end difference:", bad or "none")
