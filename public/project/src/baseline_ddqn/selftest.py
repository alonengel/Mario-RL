"""Quick checks for the baseline package (seconds, no training).

    python -m baseline_ddqn.selftest

1. net: the tutorial CNN gives (B, n_actions) for (B, 4, 84, 84) uint8 input; online == target at init.
2. fast layers: MarioNet(fast_layers=True) built from the same seed gives the same outputs as the
   standard net (largest difference printed), on cpu and on cuda if available.
3. env + replay buffer: a few env steps; the frame-stack identity s'[:-1] == s[1:] holds and the
   buffer rebuilds s' exactly.
"""
from __future__ import annotations

import numpy as np
import torch

from .agent import ReplayBuffer
from .net import MarioNet


def check_net_and_fast_layers(tol: float = 1e-4) -> None:
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(0)
        std = MarioNet((4, 84, 84), 2).to(dev)
        torch.manual_seed(0)
        fast = MarioNet((4, 84, 84), 2, fast_layers=True).to(dev)
        x = torch.randint(0, 256, (16, 4, 84, 84), dtype=torch.uint8, device=dev)
        with torch.no_grad():
            a, b = std(x, "online"), fast(x, "online")
            t = std(x, "target")
        assert a.shape == (16, 2), a.shape
        assert torch.equal(a, t), "online and target differ at init"
        diff = (a - b).abs().max().item()
        verdict = "same outputs" if diff < tol else "OUTPUTS DIFFER"
        print(f"net  {dev:4s} out {tuple(a.shape)}  fast-layers vs standard: {verdict}, max |diff| {diff:.1e} "
              f"(|out| up to {a.abs().max().item():.3f})")
        assert diff < tol, "fast layers are not equivalent"
        # gradients flow through BlockConv too
        fast(x, "online").sum().backward()
        assert fast.online[0].conv.weight.grad is not None


def check_env_and_buffer(steps: int = 40) -> None:
    from .env import make_env

    env = make_env("1-1", seed=0)
    s, _ = env.reset(seed=0)
    assert s.shape == (4, 84, 84) and s.dtype == np.uint8, (s.shape, s.dtype)
    buf = ReplayBuffer(16, s.shape, np.random.default_rng(0))
    pairs = []
    for i in range(steps):
        s2, r, term, trunc, info = env.step(i % 2)
        buf.add(s, i % 2, r, s2, term)
        pairs.append((s.copy(), s2.copy()))
        s = s2
        if term or trunc:
            s, _ = env.reset()
    env.close()
    # buffer holds the last 16 transitions; rebuild each one and compare
    for j in range(len(buf)):
        k = (buf.pos + j) % buf.capacity  # oldest first
        c, o = buf._slot(k)
        rebuilt = np.concatenate([buf._states[c][o][1:], buf._next_frames[c][o][None]])
        orig_s, orig_s2 = pairs[steps - len(buf) + j]
        assert np.array_equal(buf._states[c][o], orig_s) and np.array_equal(rebuilt, orig_s2)
    st, nst, a, r, d = buf.sample(8, torch.device("cpu"))
    assert st.shape == nst.shape == (8, 4, 84, 84) and st.dtype == torch.uint8
    print(f"env  obs {s.shape} uint8, {steps} steps; replay buffer rebuilds next_state exactly "
          f"({len(buf)} transitions checked, sample shapes ok)")


if __name__ == "__main__":
    print(f"torch {torch.__version__}  cuda available {torch.cuda.is_available()}")
    check_net_and_fast_layers()
    check_env_and_buffer()
    print("selftest OK")
