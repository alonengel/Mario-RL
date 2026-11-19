"""A strided convolution written so AMD GPUs run it fast. Needs only PyTorch.

The Mario networks (the PyTorch tutorial's DQN and Stable-Baselines3's CnnPolicy)
start with two convolutions that slide their window several pixels at a time
("strided"). AMD's GPU library is slow at exactly those two on the RX 7900 XTX.

A convolution whose window is 2s pixels wide and moves s pixels at a time is the
same function as:
  1. cut the picture into s x s blocks and stack each block's pixels as channels
  2. run a 2x2 convolution that moves one block at a time

BlockConv is that second form. It has the same number of weights as the strided
layer and gives the same outputs for the same weights. On NVIDIA cards and on
CPUs it is not needed; on a CPU it is a little slower.

Use:
    from fast_layers import BlockConv
    BlockConv(4, 32, stride=4)      # in place of nn.Conv2d(4, 32, kernel_size=8, stride=4)
    BlockConv(32, 64, stride=2)     # in place of nn.Conv2d(32, 64, kernel_size=4, stride=2)

Check on your machine (compares outputs with the strided layers):
    python fast_layers.py
"""

import torch
import torch.nn.functional as F
from torch import nn


class BlockConv(nn.Module):
    """Same function as nn.Conv2d(in_channels, out_channels, kernel_size=2 * stride, stride=stride)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(in_channels * stride * stride, out_channels, kernel_size=2, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pixel_unshuffle(x, self.stride))   # blocks to channels, then 2x2

    def load_strided(self, strided: nn.Conv2d) -> None:
        """Copy the weights of the equivalent strided convolution into this layer."""
        s, out_c, in_c = self.stride, strided.out_channels, strided.in_channels
        # Pixel (s*i + a, s*j + b) of the window is pixel (a, b) of block (i, j):
        # weight[o, c, s*i + a, s*j + b]  becomes  weight[o, c*s*s + a*s + b, i, j]
        weight = strided.weight.view(out_c, in_c, 2, s, 2, s).permute(0, 1, 3, 5, 2, 4)
        with torch.no_grad():
            self.conv.weight.copy_(weight.reshape(out_c, in_c * s * s, 2, 2))
            self.conv.bias.copy_(strided.bias)


def main() -> None:
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    print(f"PyTorch {torch.__version__}")
    for device in devices:
        for in_channels, out_channels, stride, size in [(4, 32, 4, 84), (32, 64, 2, 20)]:
            strided = nn.Conv2d(in_channels, out_channels, kernel_size=2 * stride, stride=stride).to(device)
            block = BlockConv(in_channels, out_channels, stride).to(device)
            block.load_strided(strided)
            frames = torch.rand(8, in_channels, size, size, device=device)
            with torch.no_grad():
                difference = (strided(frames) - block(frames)).abs().max().item()
            verdict = "same outputs" if difference < 1e-4 else "OUTPUTS DIFFER"
            print(f"{device:5s} window {2 * stride}, step {stride}: {verdict}, largest difference {difference:.1e}")


if __name__ == "__main__":
    main()
