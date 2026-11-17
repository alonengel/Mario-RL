"""SB3's image network, written so AMD GPUs run it fast.

Stable-Baselines3's CnnPolicy looks at the screen through three convolution
layers. Two of them slide their window several pixels at a time ("strided").
AMD's GPU library is slow at exactly those two: measured on an RX 7900 XTX,
they left a whole PPO run on the GPU no faster than on the CPU.

A convolution whose window is 2s pixels wide and moves s pixels at a time is the
same function as:
  1. cut the picture into s x s blocks and stack each block's pixels as channels
  2. run a 2x2 convolution that moves one block at a time

FastNatureCNN writes the two strided layers that way. It has the same number of
weights as SB3's NatureCNN, gives the same outputs for the same weights, and SB3
initialises it the same way. Measured on the RX 7900 XTX, the network's learning
step on 256 frames drops from 47 ms to 5 ms, and a whole PPO run with 8
environments is about 1.4 to 1.5x faster. On the CPU it is about 7% slower in a
whole run, so on a machine without an AMD GPU there is no speed reason to use it.
It still works there, which is what you need to load a model that was trained
with it.

The rewritten layer itself (BlockConv) is in fast_layers.py, which needs only
PyTorch. This file adds the Stable-Baselines3 wrapper around it.

Use:
    from fast_cnn import FastNatureCNN
    PPO("CnnPolicy", env, policy_kwargs={"features_extractor_class": FastNatureCNN}, ...)

Check on your machine (compares outputs and speed with SB3's network):
    python fast_cnn.py
"""

import statistics
import time

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, NatureCNN
from torch import nn

from fast_layers import BlockConv   # the rewritten layer itself; that file needs only PyTorch


class FastNatureCNN(BaseFeaturesExtractor):
    """Drop-in replacement for SB3's NatureCNN. Expects 84x84 frames, like NatureCNN's usual input."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = 512) -> None:
        super().__init__(observation_space, features_dim)
        channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            BlockConv(channels, 32, stride=4),              # NatureCNN: Conv2d(channels, 32, 8, stride=4)
            nn.ReLU(),
            BlockConv(32, 64, stride=2),                    # NatureCNN: Conv2d(32, 64, 4, stride=2)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),     # already moves one pixel at a time
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():   # one forward pass to find the size after flattening
            n_flatten = self.cnn(torch.as_tensor(observation_space.sample()[None]).float()).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flatten, features_dim), nn.ReLU())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))

    def load_nature_cnn(self, original: NatureCNN) -> None:
        """Copy the weights of an SB3 NatureCNN, so both give the same outputs."""
        self.cnn[0].load_strided(original.cnn[0])
        self.cnn[2].load_strided(original.cnn[2])
        self.cnn[4].load_state_dict(original.cnn[4].state_dict())
        self.linear.load_state_dict(original.linear.state_dict())


def _step_ms(network: nn.Module, frames: torch.Tensor, repeats: int = 12, warmup: int = 4) -> float:
    """Median milliseconds for one learning step (forward, backward, optimizer) on these frames."""
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-4)
    times = []
    for index in range(repeats + warmup):
        start = time.perf_counter()
        optimizer.zero_grad()
        network(frames).pow(2).mean().backward()
        optimizer.step()
        if frames.is_cuda:
            torch.cuda.synchronize()   # wait for the GPU to finish before stopping the clock
        if index >= warmup:
            times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times)


def main() -> None:
    space = spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)   # 4 stacked 84x84 frames
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    print(f"PyTorch {torch.__version__}")
    for device in devices:
        original = NatureCNN(space).to(device)
        fast = FastNatureCNN(space).to(device)
        fast.load_nature_cnn(original)
        frames = torch.rand(256, 4, 84, 84, device=device)
        with torch.no_grad():
            expected = original(frames)
            difference = (expected - fast(frames)).abs().max().item()
        verdict = "same outputs" if difference < 1e-4 else "OUTPUTS DIFFER"
        print(f"{device:5s} {verdict}: largest difference {difference:.1e} "
              f"(outputs are up to {expected.abs().max().item():.1f})")
        print(f"      learning step on 256 frames: SB3 network {_step_ms(original, frames):6.1f} ms, "
              f"FastNatureCNN {_step_ms(fast, frames):6.1f} ms")


if __name__ == "__main__":
    main()
