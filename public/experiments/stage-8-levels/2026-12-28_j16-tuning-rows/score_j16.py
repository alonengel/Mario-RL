"""Score the J16 networks with the 12-button table protocol: 1-1, 30 games, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap;
DDQN greedy, PPO deterministic (as summary.csv). One network per call: python score_j16.py <run> <out.csv>"""
import os, sys, csv, json
os.environ["MARIO_ACTIONS"] = "complex12"
sys.path.insert(0, "A:/courses/reinforcement learning/project/Mario-RL-b12/public/project/src")
import numpy as np, torch
torch.set_num_threads(2)
from generalization.loaders import load_checkpoint
from mario_common.evaluate import evaluate
from innovation_eval.master_table import recolored_env
run, out = sys.argv[1], sys.argv[2]
d = "A:/courses/reinforcement learning/project/node-networks/checkpoints/2026-12-26_j16-ppo-main-b12/j16_" + run
path = d + ("/checkpoint_final.zip" if run.startswith("ppo") else "/checkpoint_final.pt")
pol = load_checkpoint(path, "cpu", ppo_mode="deterministic")
pol.begin_eval(1000)
res = evaluate(pol, make_env_fn=lambda: recolored_env(None, "1-1", pol.obs_type), on_episode_start=pol.on_episode_start,
               episodes=30, seed=1000, eps=0.05, random_start_max=30, start_mode="mixed", max_steps_per_episode=2000, level="1-1")
rows = res["rows"] if "rows" in res else res["episodes_rows"]
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
xs = [float(r["max_x"]) for r in rows]
print(json.dumps({"run": run, "mean_max_x": round(float(np.mean(xs)), 1), "flags": int(sum(int(r["flag_get"]) for r in rows)), "n": len(rows)}))
