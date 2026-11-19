"""Mario RL smoke test.

Checks that the whole stack works on this machine and measures how fast it is:
  1. raw emulator speed (one environment, random actions)
  2. a short PPO run with a CNN policy on the CPU, and on the GPU if PyTorch sees one

Needs Python 3.13+ and a PyTorch build that matches your hardware (CPU, CUDA or ROCm).
If anything else is missing, the script prints the exact pip command to run.

The PPO test also reports speed in the first and last quarter of the run. A big
drop means the machine slows down under sustained load, and the last-quarter
number is the one to plan with.

Usage:
    python mario_smoke_test.py                      # 8 envs, 100,000 steps per device
    python mario_smoke_test.py --n-envs 4 --steps 20000
    python mario_smoke_test.py --devices cuda       # GPU run only
    python mario_smoke_test.py --fast-cnn           # use the faster image network in fast_cnn.py
"""

import argparse
import importlib.util
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version

ENV_ID = "SuperMarioBros-1-1-v0"
FRAME_SKIP = 4   # the agent acts once every 4 emulator frames
N_STACK = 4      # the agent sees the last 4 frames

# pip name -> module name it provides
REQUIRED = {
    "torch": "torch",
    "stable-baselines3": "stable_baselines3",
    "gymnasium": "gymnasium",
    "gym-super-mario-bros": "gym_super_mario_bros",
    "nes-py": "nes_py",
    "opencv-python-headless": "cv2",
}


def check_dependencies() -> None:
    """Stop with a clear install command if a required package is missing."""
    missing = [pip_name for pip_name, module in REQUIRED.items()
               if importlib.util.find_spec(module) is None]
    if not missing:
        return
    python = sys.executable
    if " " in python:  # quote the path; PowerShell also needs the call operator
        python = f'& "{python}"' if platform.system() == "Windows" else f'"{python}"'
    print("Missing packages: " + ", ".join(missing))
    print("Install them into this same Python with:\n")
    print(f"    {python} -m pip install " + " ".join(missing))
    if "torch" in missing:
        print("\nFor torch, pick the build for your hardware first (CPU, CUDA or ROCm).")
    sys.exit(1)


def installed_version(pip_name: str) -> str:
    try:
        return version(pip_name)
    except PackageNotFoundError:
        return "installed (version not recorded)"


def torch_build(torch) -> str:
    """Say which kind of PyTorch build this is: CUDA, ROCm or CPU-only."""
    if getattr(torch.version, "cuda", None):
        return f"CUDA {torch.version.cuda}"
    if getattr(torch.version, "hip", None):
        return f"ROCm {torch.version.hip}"
    return "CPU-only"


def keep_on_fast_cores() -> bool:
    """Ask Windows not to move this process to the slow cores. True if it worked.

    Windows can decide that a busy program is background work. On a CPU with fast
    and slow cores (Intel 12th generation and later) it then moves the program to
    the slow cores after about 8 seconds and keeps it there, however busy it is.
    Measured on this machine, that left the 16 fast threads idle and stalled the
    CPU test. Each process has to ask for itself, so the environment workers call
    this too.
    """
    if platform.system() != "Windows":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):   # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("Version", wintypes.ULONG),
                    ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        # Version 1; take control of "execution speed" throttling (0x1); 0 = never throttle.
        state = PowerThrottling(1, 0x1, 0)
        process_power_throttling = 4   # which process setting to change
        return bool(kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(), process_power_throttling,
            ctypes.byref(state), ctypes.sizeof(state)))
    except (AttributeError, OSError):   # Windows too old to have this setting
        return False


def make_env(seed: int):
    """Return a function that builds one wrapped Mario environment."""

    def _init():
        import gym_super_mario_bros
        from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
        from nes_py.wrappers import JoypadSpace
        from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv, WarpFrame

        keep_on_fast_cores()                         # this runs inside the worker process
        env = gym_super_mario_bros.make(ENV_ID)
        env = JoypadSpace(env, SIMPLE_MOVEMENT)      # 7 actions instead of 256
        env = MaxAndSkipEnv(env, skip=FRAME_SKIP)
        env = WarpFrame(env)                         # grayscale, 84x84
        env.reset(seed=seed)
        return env

    return _init


def emulator_speed(frames: int = 3000) -> float:
    """Raw emulator frames per second on one core, random actions, no wrappers."""
    import gym_super_mario_bros
    from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
    from nes_py.wrappers import JoypadSpace

    env = JoypadSpace(gym_super_mario_bros.make(ENV_ID), SIMPLE_MOVEMENT)
    env.reset(seed=0)
    start = time.perf_counter()
    for _ in range(frames):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            env.reset()
    elapsed = time.perf_counter() - start
    env.close()
    return frames / elapsed


def ppo_speed(device: str, n_envs: int, steps: int, use_fast_cnn: bool = False) -> dict:
    """Agent steps per second for a PPO run with a CNN policy.

    Returns the overall speed plus the speed in the first and last quarter of the
    run, so a machine that slows down under sustained load is easy to spot.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack

    class CycleTimer(BaseCallback):
        """Records steps per second for every collect-then-update cycle."""

        def _on_training_start(self) -> None:
            self.rates = []
            self._time = time.perf_counter()
            self._steps = 0

        def _on_rollout_start(self) -> None:
            now = time.perf_counter()
            if self.num_timesteps > self._steps:
                self.rates.append((self.num_timesteps - self._steps) / (now - self._time))
            self._time, self._steps = now, self.num_timesteps

        def _on_step(self) -> bool:
            return True

    policy_kwargs = None
    if use_fast_cnn:   # same network, written so AMD GPUs run it fast (see fast_cnn.py)
        from fast_cnn import FastNatureCNN
        policy_kwargs = {"features_extractor_class": FastNatureCNN}

    venv = SubprocVecEnv([make_env(seed) for seed in range(n_envs)])
    venv = VecFrameStack(venv, n_stack=N_STACK)
    model = PPO(
        "CnnPolicy",
        venv,
        n_steps=128,
        batch_size=256,
        n_epochs=4,
        policy_kwargs=policy_kwargs,
        device=device,
        verbose=0,
    )
    timer = CycleTimer()
    start = time.perf_counter()
    model.learn(total_timesteps=steps, callback=timer)
    elapsed = time.perf_counter() - start
    done_steps = model.num_timesteps
    venv.close()

    result = {"overall": done_steps / elapsed, "first": None, "last": None}
    quarter = len(timer.rates) // 4
    if quarter >= 2:
        result["first"] = sum(timer.rates[:quarter]) / quarter
        result["last"] = sum(timer.rates[-quarter:]) / quarter
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Mario RL smoke test")
    parser.add_argument("--n-envs", type=int, default=8, help="parallel environments")
    parser.add_argument("--steps", type=int, default=100_000,
                        help="agent steps per device (long enough to show slowdowns)")
    parser.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="devices to test, e.g. cpu cuda (default: cpu, plus cuda if available)",
    )
    parser.add_argument("--fast-cnn", action="store_true",
                        help="use the image network in fast_cnn.py (same outputs, much faster on AMD GPUs)")
    args = parser.parse_args()

    print(f"Python {platform.python_version()} on {platform.system()}")
    if keep_on_fast_cores():
        print("Windows background throttling: switched off for this program")
    check_dependencies()

    import torch

    for pip_name in REQUIRED:
        print(f"  {pip_name:24s} {installed_version(pip_name)}")

    gpu = torch.cuda.is_available()
    devices = args.devices or (["cpu", "cuda"] if gpu else ["cpu"])
    print(f"PyTorch build: {torch_build(torch)} ({torch.__version__})")
    if gpu:
        print(f"GPU visible to PyTorch: yes ({torch.cuda.get_device_name(0)})")
    else:
        print("GPU visible to PyTorch: no, so only the CPU is tested")

    fps = emulator_speed()
    print(f"\nEmulator: {fps:,.0f} frames/s on one core "
          f"(about {fps / FRAME_SKIP:,.0f} agent steps/s per environment)")

    network = "CnnPolicy with FastNatureCNN" if args.fast_cnn else "CnnPolicy"
    print(f"\nPPO with {network}, {args.n_envs} environments, {args.steps:,} steps per device")
    results = {}
    slowed = False
    for device in devices:
        try:
            speed = ppo_speed(device, args.n_envs, args.steps, args.fast_cnn)
        except Exception as error:  # report and keep going, so one bad device doesn't hide the other
            print(f"  {device:5s} FAILED: {type(error).__name__}: {error}")
            continue
        results[device] = speed
        line = f"  {device:5s} {speed['overall']:6,.0f} steps/s overall"
        if speed["first"] is not None:
            line += f" | first quarter {speed['first']:,.0f} | last quarter {speed['last']:,.0f}"
            slowed = slowed or speed["last"] < 0.8 * speed["first"]
        print(line)

    if slowed:
        print("\nSpeed dropped during a run. The workload itself is steady, so the machine is")
        print("slowing down under sustained load: heat, a power limit, or Windows giving a")
        print("background window less CPU. Plan with the last-quarter numbers.")

    # Sustained speed is what matters for real runs, so prefer the last-quarter figure.
    sustained = {d: (s["last"] or s["overall"]) for d, s in results.items()}
    if "cpu" in sustained and "cuda" in sustained:
        ratio = sustained["cuda"] / sustained["cpu"]
        print(f"\nGPU is {ratio:.1f}x the CPU at sustained speed on this machine.")
    for device, speed in sustained.items():
        hours = 1_000_000 / speed / 3600
        print(f"A 1M-step run on {device} would take about {hours:.1f} h at sustained speed.")


if __name__ == "__main__":   # required on Windows, where environments start in new processes
    main()
