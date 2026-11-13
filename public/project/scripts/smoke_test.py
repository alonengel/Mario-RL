"""Smoke test for a training machine: GPU backend + Mario env + a short DQN-style update benchmark.

Run from the repo root:  python public/project/scripts/smoke_test.py
Paste the full output into alon/compute/hardware.md (or your own NOTES.md).
"""
from __future__ import annotations

import platform
import time


def gpu_report():
    import torch

    print(f"python      {platform.python_version()}  ({platform.platform()})")
    print(f"torch       {torch.__version__}")
    backend = "ROCm/HIP " + str(torch.version.hip) if torch.version.hip else f"CUDA {torch.version.cuda}"
    print(f"backend     {backend}")
    print(f"available   {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device      {torch.cuda.get_device_name(0)}")
        print(f"arch list   {torch.cuda.get_arch_list()}")
        print(f"vram        {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
    return torch


def env_report(steps: int = 500):
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace

    env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
    env = JoypadSpace(env, [["right"], ["right", "A"]])
    obs, info = env.reset(seed=0)
    t0 = time.perf_counter()
    for _ in range(steps):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            obs, info = env.reset()
    dt = time.perf_counter() - t0
    env.close()
    print(f"env         SuperMarioBros-1-1-v0 obs={obs.shape}  {steps / dt:.0f} steps/s (1 env, CPU)")


def dqn_benchmark(torch, device: str, updates: int = 2000, amp: bool = False) -> float:
    """Time `updates` gradient steps of the PyTorch-tutorial Mario CNN on random 4x84x84 batches."""
    nn = torch.nn
    net = nn.Sequential(
        nn.Conv2d(4, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
        nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(), nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, 2),
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=2.5e-4)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    x = torch.rand(32, 4, 84, 84, device=device)
    y = torch.rand(32, 2, device=device)
    loss = None
    for i in range(updates + 50):
        if i == 50:  # warm-up excluded (MIOpen/cuDNN autotuning)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            loss = nn.functional.smooth_l1_loss(net(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ok = torch.isfinite(loss).item()
    print(f"dqn bench   {device:4s} amp={amp!s:5s} {updates / dt:7.0f} updates/s  final loss finite={ok}")
    return dt


if __name__ == "__main__":
    torch = gpu_report()
    try:
        env_report()
    except Exception as e:  # report and continue: the GPU part is still useful
        print(f"env         FAILED: {type(e).__name__}: {e}")
    dqn_benchmark(torch, "cpu", updates=200)
    if torch.cuda.is_available():
        dqn_benchmark(torch, "cuda", amp=False)
        dqn_benchmark(torch, "cuda", amp=True)
