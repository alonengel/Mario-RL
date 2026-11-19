"""DQN update benchmark: the tutorial CNN against the same network with rewritten layers.

Uses the same loop as public/project/scripts/smoke_test.py (SmoothL1, Adam lr 2.5e-4,
50 warm-up updates excluded), so at the default batch of 32 the updates/s can be
compared with the team's table in public/docs/agent-instructions/compute.md.
Needs only PyTorch, and fast_layers.py and mario_smoke_test.py next to this file.

Run:
    python alon/compute/dqn_update_benchmark.py                 # batch 32, like the team smoke test
    python alon/compute/dqn_update_benchmark.py --batch 256     # bigger batches show raw GPU power
    python alon/compute/dqn_update_benchmark.py --amp           # mixed precision on the GPU
    python alon/compute/dqn_update_benchmark.py --fused         # Adam as one GPU step per tensor
"""

import argparse
import time

import torch
from torch import nn

from fast_layers import BlockConv   # needs only PyTorch
from mario_smoke_test import keep_on_fast_cores   # standard library only at import time


def network(rewritten: bool) -> nn.Sequential:
    """The PyTorch-tutorial Mario CNN, optionally with its two strided layers rewritten."""
    if rewritten:
        first = [BlockConv(4, 32, stride=4), nn.ReLU(), BlockConv(32, 64, stride=2), nn.ReLU()]
    else:
        first = [nn.Conv2d(4, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU()]
    return nn.Sequential(*first, nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten(),
                         nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, 2))


def updates_per_second(device: str, rewritten: bool, updates: int, batch: int, amp: bool,
                       fused: bool = False) -> float:
    net = network(rewritten).to(device)
    # Only pass fused when asked: fused=False would pick PyTorch's slowest Adam, not its default.
    adam_options = {"fused": True} if fused and device == "cuda" else {}
    optimizer = torch.optim.Adam(net.parameters(), lr=2.5e-4, **adam_options)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    frames = torch.rand(batch, 4, 84, 84, device=device)
    targets = torch.rand(batch, 2, device=device)
    for index in range(updates + 50):
        if index == 50:   # warm-up is not timed
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            loss = nn.functional.smooth_l1_loss(net(frames), targets)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    if device == "cuda":
        torch.cuda.synchronize()   # wait for the GPU to finish before stopping the clock
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"loss is not finite on {device}")
    return updates / (time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description="DQN update benchmark")
    parser.add_argument("--batch", type=int, default=32, help="frames per update (team smoke test: 32)")
    parser.add_argument("--amp", action="store_true", help="mixed precision (GPU only)")
    parser.add_argument("--fused", action="store_true", help="fused Adam (GPU only)")
    args = parser.parse_args()

    keep_on_fast_cores()   # on Windows the CPU row is otherwise sometimes run on the slow cores
    options = (", mixed precision" if args.amp else "") + (", fused Adam" if args.fused else "")
    print(f"PyTorch {torch.__version__}, batch {args.batch}{options}")
    gpu_only = args.amp or args.fused
    runs = [] if gpu_only else [("cpu", max(20, 6400 // args.batch))]
    if torch.cuda.is_available():
        runs.append(("cuda", max(100, 64000 // args.batch)))
    for device, updates in runs:
        amp = args.amp and device == "cuda"
        tutorial = updates_per_second(device, False, updates, args.batch, amp, args.fused)
        rewritten = updates_per_second(device, True, updates, args.batch, amp, args.fused)
        print(f"{device:5s} tutorial network {tutorial:6.0f} updates/s ({tutorial * args.batch:8,.0f} frames/s) | "
              f"rewritten layers {rewritten:6.0f} updates/s ({rewritten * args.batch:8,.0f} frames/s)")


if __name__ == "__main__":
    main()
