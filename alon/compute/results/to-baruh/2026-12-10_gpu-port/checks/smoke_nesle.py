"""First test of the HIP build of nesle._cuda_core on the AMD card (run through gate2).

1. NeSLE's own smoke test (scripts/build_cuda_extension.py): synthetic batch and a NOP ROM.
2. Super Mario Bros.: boot, step, read RAM, render, and hand the device buffers to torch through DLPack.
"""
import os
import sys
import time

import numpy as np
import torch  # first: it loads the HIP runtime that the module links against

print("torch", torch.__version__, "hip", torch.version.hip, torch.cuda.get_device_name(0), flush=True)
from nesle import _cuda_core as c  # noqa: E402

print("module:", c.__file__, flush=True)

b = c.CudaBatch(2, 4)
obs = b.reset()
r = b.step([0x80, 0x00])
assert obs.shape == (2, 240, 256, 3), obs.shape
assert r["rewards"].shape == (2,)
assert b.ram().shape == (2, 2048)
rom = bytearray(b"NES\x1a" + bytes([2, 1, 0, 0]) + bytes(8))
rom.extend(bytes([0xEA]) * (32 * 1024))
rom[16 + 0x7FFC] = 0x00
rom[16 + 0x7FFD] = 0x80
rom.extend(bytes(8 * 1024))
cb = c.CudaBatch(1, 1, bytes(rom))
cb.reset()
cb.step([0x00])
assert cb.name == "cuda-console", cb.name
print("1. NeSLE smoke test: ok", flush=True)
del b, cb

import gym_super_mario_bros  # noqa: E402

ROM = open(os.path.join(os.path.dirname(gym_super_mario_bros.__file__), "_roms", "super-mario-bros.nes"), "rb").read()
n = 4
b = c.CudaBatch(n, 1, ROM)
b.reset()
for _ in range(120):
    b.step(np.zeros(n, np.uint8), render_frame=False, copy_obs=False)
ram = b.ram()
print("2. SMB booted: RAM", ram.shape, ram.dtype, "non-zero bytes in env 0:", int((ram[0] != 0).sum()),
      "all envs equal:", bool((ram == ram[0]).all()), flush=True)

t_ram = torch.utils.dlpack.from_dlpack(b.ram_device())
print("   ram_device -> torch:", tuple(t_ram.shape), t_ram.dtype, t_ram.device,
      "equal to the host copy:", bool((t_ram.cpu().numpy() == ram).all()), flush=True)
b.render_device()
fr = torch.utils.dlpack.from_dlpack(b.frames_device())
print("   frames_device -> torch:", tuple(fr.shape), fr.dtype, fr.device,
      "distinct colours in env 0:", int(torch.unique(fr[0].reshape(-1, 3), dim=0).shape[0]), flush=True)
host = np.asarray(b.render())
print("   render() host copy equal to the device frames:", bool((fr.cpu().numpy() == host).all()), flush=True)

masks = torch.full((n,), 0x80, dtype=torch.uint8, device="cuda")
b.step_device(masks.contiguous(), auto_reset=False, synchronize=True)
print("   step_device with a torch tensor: ok", flush=True)

for m in (1, 22, 512):
    bb = c.CudaBatch(m, 1, ROM)
    bb.reset()
    a = np.full(m, 0x80, np.uint8)
    for _ in range(20):
        bb.step(a, render_frame=False, copy_obs=False)
    torch.cuda.synchronize()
    t = time.perf_counter()
    k = 200
    for _ in range(k):
        bb.step(a, render_frame=False, copy_obs=False)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    print(f"   {m} games, game only, 1 frame per call: {m * k / dt:,.0f} frames/s ({dt / k * 1000:.2f} ms per call)", flush=True)
    del bb
print("smoke_nesle ok")
