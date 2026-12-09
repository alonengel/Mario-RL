"""NesleVecEnv vs the CPU pipeline (baseline_ddqn.env.make_env), same level and actions: observations, rewards, dones."""
import sys, numpy as np
sys.path.insert(0, r"A:/courses/reinforcement learning/project/Mario-RL-rec/public/project/src")
from baseline_ddqn.env import make_env, ACTIONS
from gpu_env.nesle_vec import NesleVecEnv
SD = r"A:/courses/reinforcement learning/project/gpu-nes/states"
for lv in ("1-1", "4-2", "1-3", "6-4"):
    v = NesleVecEnv([lv], 1, ACTIONS, SD); o_g = v.reset()
    e = make_env(lv); o_c, _ = e.reset(seed=0)
    rng = np.random.default_rng(11); acts = rng.integers(len(ACTIONS), size=400)
    eq0 = np.array_equal(o_g[0], np.asarray(o_c)); diffs = []; R = [0.0, 0.0]; t = 0; first_bad = None
    for t, a in enumerate(acts, 1):
        og, rg, dg, ig = v.step(np.array([a]))
        oc, rc, te, tr, ic = e.step(int(a))
        R[0] += float(rg[0]); R[1] += float(rc)
        if dg[0] or te or tr:
            same_end = bool(dg[0]) == bool(te or tr)
            print(f"{lv}: ended at step {t}: GPU done={bool(dg[0])} CPU done={te or tr} | return GPU {R[0]:.1f} CPU {R[1]:.1f} | x GPU {ig[0]['x_pos']} CPU {ic['x_pos']}")
            break
        d = np.abs(og[0].astype(int) - np.asarray(oc).astype(int)); diffs.append((d > 0).mean())
        if (abs(rg[0] - rc) > 1e-6 or ig[0]["x_pos"] != ic["x_pos"]) and first_bad is None: first_bad = (t, float(rg[0]), float(rc), ig[0]["x_pos"], ic["x_pos"])
    print(f"   start obs equal: {eq0}; share of pixels differing: mean {np.mean(diffs)*100:.3f}%, worst step {max(diffs)*100:.3f}%; steps with any pixel diff: {sum(x > 0 for x in diffs)}/{len(diffs)}; first reward/x mismatch: {first_bad}")
    e.close(); v.close()
