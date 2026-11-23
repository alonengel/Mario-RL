"""Is the DDQN forward pass bit-reproducible on this GPU? (why --deterministic runs still split)

Loads one checkpoint (weights_only=True), builds N fixed 1-1 observations (seeded env, seeded random
actions), and computes Q_online the way greedy_action() does (batch 1), R times per observation, plus
batch-32 forwards R times. Reports repeats that differ inside this process and writes the first
repeat's Q-values, so separate processes can be compared bit for bit.

usage: python diag_infer.py --src <public/project/src> --ckpt <checkpoint.pt> --out <dir>
                            [--deterministic] [--n-obs 400] [--repeats 20]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--out", required=True)
p.add_argument("--deterministic", action="store_true")
p.add_argument("--n-obs", type=int, default=400)
p.add_argument("--repeats", type=int, default=20)
p.add_argument("--find-mode", default=None, help="MIOPEN_FIND_MODE for this process (set before torch loads)")
p.add_argument("--find-mode-late", default=None, help="MIOPEN_FIND_MODE set after torch and the GPU are up")
a = p.parse_args()
if a.find_mode:
    os.environ["MIOPEN_FIND_MODE"] = a.find_mode
sys.path.insert(0, a.src)
if a.deterministic:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

if a.deterministic:
    torch.use_deterministic_algorithms(True)
if a.find_mode_late:  # after torch is imported and the GPU is initialised, before the first conv
    torch.zeros(1, device="cuda").add_(1)
    os.environ["MIOPEN_FIND_MODE"] = a.find_mode_late
from baseline_ddqn.env import make_env  # noqa: E402
from baseline_ddqn.net import MarioNet  # noqa: E402

os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda")
ck = torch.load(a.ckpt, map_location=dev, weights_only=True)
state = ck["model"]
net = MarioNet(tuple(ck.get("state_dim") or (4, 84, 84)), int(ck["n_actions"]),
               fast_layers="online.0.conv.weight" in state).float().to(dev)
net.load_state_dict(state)
net.eval()

env = make_env("1-1", seed=0)
obs, _ = env.reset(seed=0)
rng = np.random.default_rng(7)
X = []
while len(X) < a.n_obs:
    X.append(np.asarray(obs, dtype=np.uint8))
    obs, _, term, trunc, _ = env.step(int(rng.integers(2)))
    if term or trunc:
        obs, _ = env.reset()
env.close()
X = np.stack(X)

t0 = time.perf_counter()
q1 = np.zeros((a.n_obs, int(ck["n_actions"])), dtype=np.float32)
b1_bad, b1_maxd, flips = 0, 0.0, 0
with torch.no_grad():
    for i in range(a.n_obs):
        s = torch.from_numpy(X[i]).to(dev).unsqueeze(0)
        outs = [net(s, model="online").cpu().numpy()[0] for _ in range(a.repeats)]
        q1[i] = outs[0]
        if any(not np.array_equal(o, outs[0]) for o in outs[1:]):
            b1_bad += 1
            b1_maxd = max(b1_maxd, max(float(np.abs(o - outs[0]).max()) for o in outs[1:]))
            flips += any(int(o.argmax()) != int(outs[0].argmax()) for o in outs[1:])
    q32 = []
    b32_bad = 0
    for j in range(a.n_obs // 32):
        s = torch.from_numpy(X[j * 32:(j + 1) * 32]).to(dev)
        outs = [net(s, model="online").cpu().numpy() for _ in range(a.repeats)]
        q32.append(outs[0])
        b32_bad += any(not np.array_equal(o, outs[0]) for o in outs[1:])
q32 = np.concatenate(q32)
np.save(os.path.join(a.out, "q_b1.npy"), q1)
np.save(os.path.join(a.out, "q_b32.npy"), q32)
margin = np.abs(q1[:, 0] - q1[:, 1]) if q1.shape[1] == 2 else None
res = {
    "deterministic": a.deterministic, "find_mode": a.find_mode, "find_mode_late": a.find_mode_late,
    "n_obs": a.n_obs, "repeats": a.repeats,
    "b1_obs_with_differing_repeats": b1_bad, "b1_max_abs_diff": b1_maxd, "b1_argmax_flips": flips,
    "b32_batches_with_differing_repeats": b32_bad, "n_b32_batches": a.n_obs // 32,
    "b1_vs_b32_identical_rows": int(sum(np.array_equal(q1[i], q32[i]) for i in range(len(q32)))),
    "sha256_q_b1": hashlib.sha256(q1.tobytes()).hexdigest()[:16],
    "sha256_q_b32": hashlib.sha256(q32.tobytes()).hexdigest()[:16],
    "obs_sha256": hashlib.sha256(X.tobytes()).hexdigest()[:16],
    "min_margin": float(margin.min()) if margin is not None else None,
    "seconds": round(time.perf_counter() - t0, 1), "torch": torch.__version__, "hip": torch.version.hip,
}
json.dump(res, open(os.path.join(a.out, "diag.json"), "w"), indent=1)
print(json.dumps(res), flush=True)
