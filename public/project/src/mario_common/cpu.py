"""CPU placement helpers for hand-started runs (baruh/perf/PLAN.md, A1 and A2). Both are opt-in.

    from mario_common.cpu import keep_on_fast_cores, set_torch_threads

keep_on_fast_cores()   (A2, trainers' --fast-cores)
    Ported from alon/compute/mario_smoke_test.py. On Windows, asks the OS not to apply "execution
    speed" power throttling (EcoQoS) to this process. On hybrid Intel CPUs (12th gen and later, e.g.
    this PC's i7-14700 8P+12E and Alon's 13700K) Windows can otherwise decide a busy, unfocused
    process is background work and move it to the E-cores after ~8 s (Alon measured PPO 597 -> 291
    steps/s). Each process has to ask for itself, so SubprocVecEnv workers call it too. On other
    operating systems, or on a Windows too old to know the setting, it does nothing and returns
    False. It changes scheduling only, never results.

set_torch_threads(n)   (A1, trainers' --torch-threads)
    torch.set_num_threads(n) for this process (intra-op CPU threads, default = number of physical
    cores, 20 on this PC). It does not touch the GPU math. The OpenMP/MKL pools of a process can
    also be capped before it starts with the environment variables OMP_NUM_THREADS / MKL_NUM_THREADS
    (PowerShell: $env:OMP_NUM_THREADS = "1"); those are read once when torch is imported and are
    inherited by spawned workers, while set_num_threads works at any time. CPU float reductions may
    round differently with a different thread count, so compare runs at the same setting.

No torch import at module level (an env worker that never needs torch stays torch-free).
"""
from __future__ import annotations

import platform


def keep_on_fast_cores() -> bool:
    """Ask Windows not to move this process to the slow cores. True if the call succeeded."""
    if platform.system() != "Windows":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):  # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("Version", wintypes.ULONG),
                    ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        # Version 1; take control of "execution speed" throttling (0x1); state 0 = never throttle.
        state = PowerThrottling(1, 0x1, 0)
        process_power_throttling = 4  # ProcessPowerThrottling in PROCESS_INFORMATION_CLASS
        return bool(kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(), process_power_throttling,
            ctypes.byref(state), ctypes.sizeof(state)))
    except (AttributeError, OSError):  # Windows too old to have this setting
        return False


def set_torch_threads(n: int) -> int:
    """torch.set_num_threads(n) if n > 0 (0 = leave torch's default). Returns the thread count in effect."""
    import torch

    if n < 0:
        raise ValueError(f"torch threads must be >= 0, got {n}")
    if n > 0:
        torch.set_num_threads(int(n))
    return torch.get_num_threads()
