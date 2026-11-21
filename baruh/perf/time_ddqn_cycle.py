"""Time one DDQN training cycle (act -> env.step -> cache -> learn) on 1 env, split by phase,
and the parts of learn() (sample on CPU, host->device copy, forward/backward/step, .item syncs).
Light: one process, hard wall cap (--seconds, default 25).

    PYTHONPATH=public/project/src python baruh/perf/time_ddqn_cycle.py [--seconds 25] [--threads N]
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--seconds", type=float, default=25.0)
p.add_argument("--threads", type=int, default=0)
p.add_argument("--eps", type=float, default=0.1, help="fixed epsilon (0.1 = late-training floor)")
a = p.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)

from baseline_ddqn.agent import DDQNAgent, DDQNConfig  # noqa: E402
from baseline_ddqn.env import make_env  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", "| torch threads", torch.get_num_threads())

env = make_env("1-1", seed=0)
cfg = DDQNConfig(burnin=600, buffer_size=20_000)
agent = DDQNAgent(env.observation_space.shape, env.action_space.n, cfg, dev, seed=0)
state, info = env.reset(seed=0)

T = defaultdict(float)
N = defaultdict(int)
deadline = time.perf_counter() + a.seconds


def clock(key, t0):
    t1 = time.perf_counter()
    T[key] += t1 - t0
    N[key] += 1
    return t1


# phase 1: fill the buffer to burn-in (random actions), timing env + cache only
while agent.curr_step < cfg.burnin and time.perf_counter() < deadline:
    action = agent.act(state)
    ns, r, term, trunc, info = env.step(action)
    agent.cache(state, ns, action, r, term)
    state = ns
    if term or trunc:
        state, info = env.reset()
agent.exploration_rate = a.eps
cfg.eps_decay = 1.0  # keep eps fixed during the measurement
cfg.eps_min = a.eps
T.clear(); N.clear()

# phase 2: the real loop, timed per phase
t_loop = time.perf_counter()
steps = 0
while time.perf_counter() < deadline:
    t = time.perf_counter()
    action = agent.act(state)
    t = clock("act (eps-greedy; greedy = GPU fwd + .item sync)", t)
    ns, r, term, trunc, info = env.step(action)
    t = clock("env.step (4 emu frames + gray + resize + stack)", t)
    agent.cache(state, ns, action, r, term)
    t = clock("cache (array_equal + copy into buffer)", t)
    q, loss = agent.learn()
    sync()
    clock("learn() total, incl. no-op calls", t)
    state = ns
    steps += 1
    if term or trunc:
        state, info = env.reset()
loop = time.perf_counter() - t_loop
print(f"\nmain loop: {steps} agent steps in {loop:.1f} s -> {steps / loop:.1f} steps/s "
      f"(updates {agent.n_updates}) [UNDER HEAVY BACKGROUND LOAD]")
for k in T:
    print(f"  {k:52s} {T[k] / steps * 1e3:7.3f} ms/agent-step  ({100 * T[k] / loop:4.1f}% of loop)")

# phase 3: break down ONE update, repeated (budget ~3 s)
def breakdown(bs, reps):
    tt = defaultdict(float)
    for _ in range(reps):
        t = time.perf_counter()
        idx_states = agent.memory.sample(bs, torch.device("cpu"))  # CPU-only: python loop + concat
        t1 = time.perf_counter(); tt["sample (CPU gather loop + concat)"] += t1 - t
        s, s2, act, rew, done = (x.to(dev, non_blocking=True) for x in idx_states)
        sync(); t2 = time.perf_counter(); tt["H2D copy (pageable)"] += t2 - t1
        est = agent.td_estimate(s, act)
        tgt = agent.td_target(rew, s2, done)
        loss = agent.loss_fn(est, tgt)
        agent.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        agent.optimizer.step()
        sync(); t3 = time.perf_counter(); tt["GPU fwd x3 + bwd + Adam"] += t3 - t2
        float(loss.item()); float(est.mean().item())
        t4 = time.perf_counter(); tt[".item() x2 (sync)"] += t4 - t3
    return {k: v / reps * 1e3 for k, v in tt.items()}


for bs in (32, 256):
    reps = 60 if bs == 32 else 20
    b = breakdown(bs, reps)
    tot = sum(b.values())
    print(f"\none update, batch {bs}: {tot:.2f} ms total -> " + ", ".join(f"{k} {v:.2f} ms" for k, v in b.items()))

# greedy forward alone (batch 1) vs batch 8
s1 = torch.from_numpy(np.asarray(state)).to(dev).unsqueeze(0)
for bsz in (1, 8):
    x = s1.repeat(bsz, 1, 1, 1)
    with torch.no_grad():
        for _ in range(5):
            agent.net(x).argmax(1).cpu()
        t0 = time.perf_counter()
        for _ in range(100):
            agent.net(x).argmax(1).cpu()
        print(f"greedy forward + D2H, batch {bsz}: {(time.perf_counter() - t0) / 100 * 1e3:.3f} ms")
env.close()
