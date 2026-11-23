"""Quick checks for the baseline package (seconds, no training).

    python -m baseline_ddqn.selftest

1. net: the tutorial CNN gives (B, n_actions) for (B, 4, 84, 84) uint8 input; online == target at init.
2. fast layers: MarioNet(fast_layers=True) built from the same seed gives the same outputs as the
   standard net (largest difference printed), on cpu and on cuda if available.
3. env + replay buffer: a few env steps; the frame-stack identity s'[:-1] == s[1:] holds and the
   buffer rebuilds s' exactly.
4. grayscale (perf A3): env.luma_gray equals gymnasium's GrayscaleObservation function on all 2**24
   RGB colours, and make_env's observations equal the old pipeline (gymnasium GrayscaleObservation
   + TorchResizeObservation + FrameStack) step for step.
5. lazy torch (perf A3): in a fresh interpreter, building and stepping make_env(resize_backend="cv2")
   does not import torch.
6. learn stats (perf A7): DDQNAgent.pop_learn_stats() equals the mean of the per-update values
   learn() returns (the old per-update .item() numbers), within 1e-12 relative.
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


def check_gray_all_colours() -> None:
    from .env import luma_gray

    w = np.array([0.2125, 0.7154, 0.0721])  # gymnasium 1.x GrayscaleObservation, keep_dim=False
    bad = 0
    for start in range(0, 1 << 24, 1 << 21):
        keys = np.arange(start, start + (1 << 21), dtype=np.uint32)
        rgb = np.stack([keys >> 16, (keys >> 8) & 255, keys & 255], axis=-1).astype(np.uint8)
        bad += int(np.count_nonzero(luma_gray(rgb) != np.sum(np.multiply(rgb, w), axis=-1).astype(np.uint8)))
    print(f"gray luma table == gymnasium grayscale on all 2**24 colours: {bad} mismatches")
    assert bad == 0, "grayscale table differs from gymnasium"


def check_env_matches_old_pipeline(steps: int = 60) -> None:
    import gym_super_mario_bros
    from gymnasium.wrappers import FrameStackObservation, GrayscaleObservation
    from nes_py.wrappers import JoypadSpace

    from .env import ACTIONS, SkipFrame, TorchResizeObservation, make_env

    old = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
    old = FrameStackObservation(TorchResizeObservation(GrayscaleObservation(
        SkipFrame(JoypadSpace(old, ACTIONS), skip=4), keep_dim=False), (84, 84)), stack_size=4)
    new = make_env("1-1", seed=0)
    a, _ = old.reset(seed=0)
    b, _ = new.reset(seed=0)
    assert np.array_equal(a, b)
    rng = np.random.default_rng(0)
    for _ in range(steps):
        act = int(rng.integers(2))
        a, ra, ta, ua, _ = old.step(act)
        b, rb, tb, ub, _ = new.step(act)
        assert np.array_equal(a, b) and ra == rb and (ta, ua) == (tb, ub), "make_env differs from the old pipeline"
        if ta or ua:
            a, _ = old.reset()
            b, _ = new.reset()
    old.close()
    new.close()
    print(f"env  make_env obs == gymnasium Grayscale + TorchResize pipeline for {steps} steps (bit-identical)")


def check_cv2_backend_is_torch_free() -> None:
    import os
    import subprocess
    import sys

    code = "; ".join([
        "import sys",
        "from baseline_ddqn.env import make_env",
        "env = make_env('1-1', seed=0, resize_backend='cv2')",
        "env.reset(seed=0)",
        "[env.step(1) for _ in range(5)]",
        "print('torch' in sys.modules)",
    ])
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    loaded = out.stdout.strip().splitlines()[-1]
    print(f"env  resize_backend='cv2' imports torch: {loaded}")
    assert loaded == "False", "the cv2 backend imported torch"


def check_learn_stats() -> None:
    from .agent import DDQNAgent, DDQNConfig

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    rng = np.random.default_rng(0)
    for dev in devices:
        torch.manual_seed(0)
        cfg = DDQNConfig(burnin=8, batch_size=8, buffer_size=64, learn_every=1, sync_every=20)
        agent = DDQNAgent((4, 84, 84), 2, cfg, torch.device(dev), seed=0)
        s = rng.integers(0, 256, (4, 84, 84), dtype=np.uint8)
        losses, qs = [], []
        for _ in range(40):
            a = agent.act(s)
            s2 = np.concatenate([s[1:], rng.integers(0, 256, (1, 84, 84), dtype=np.uint8)])
            agent.cache(s, s2, a, float(rng.normal()), False)
            q, loss = agent.learn()
            if loss is not None:  # the old per-update numbers (a sync each; only in this test)
                losses.append(float(loss.item()))
                qs.append(float(q.item()))
            s = s2
        m_loss, m_q = agent.pop_learn_stats()
        ref_loss, ref_q = float(np.mean(losses)), float(np.mean(qs))
        rel = max(abs(m_loss - ref_loss) / max(abs(ref_loss), 1e-30), abs(m_q - ref_q) / max(abs(ref_q), 1e-30))
        print(f"learn {dev:4s} {len(losses)} updates: pop_learn_stats vs mean of per-update values, "
              f"max rel diff {rel:.1e}")
        assert rel < 1e-12 and agent.pop_learn_stats() == (None, None)


if __name__ == "__main__":
    print(f"torch {torch.__version__}  cuda available {torch.cuda.is_available()}")
    check_net_and_fast_layers()
    check_env_and_buffer()
    check_gray_all_colours()
    check_env_matches_old_pipeline()
    check_cv2_backend_is_torch_free()
    check_learn_stats()
    print("selftest OK")
