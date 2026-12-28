"""Check obs_type "pixram" (baseline_ddqn/pixram.py) and CompactReplayBuffer(extra=1).

1. Observation: make_env(obs_type="pixram") and make_env(obs_type="pixels") on 1-1 in lockstep with the
   same seeded random actions (12 buttons), 200 steps with a death/reset in between: channels 0-3 must
   equal the pixels obs, channel 4 must be the band layout (rows 16k..16k+15 constant = number k, rows
   80-83 zero), and its numbers must equal ram_numbers(ram) computed from cell_solver.cells.features.
   The first 20 steps are printed: raw RAM values next to the band values.
2. Replay with an extra channel: a real pixram stream (and a synthetic one with frozen screens and short
   episodes) into CompactReplayBuffer(extra=1) and a naive list of full (state, next_state) pairs:
   every stored transition, every sample() batch and every sample_nstep(n=3) batch must match.
3. Snapshot round trip of the extra-channel buffer, and a layout mismatch (extra 0 vs 1) is refused.
4. MarioNet takes the 5 channels; DDQNAgent(obs_type="pixram") builds the buffer with extra=1.

usage (from public/project/src): python -m baseline_ddqn.pixram_check
Exit code 0 only if every comparison matched.
"""
from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("MARIO_ACTIONS", "complex12")  # before the game / env module is imported

import numpy as np
import torch

from baseline_ddqn.compact_replay import CompactReplayBuffer
from baseline_ddqn.pixram import BAND, N_NUMBERS, plane_numbers, ram_numbers
from cell_solver.cells import features

CPU = torch.device("cpu")
SHAPE = (5, 84, 84)
failures: list[str] = []


def check_observation(steps: int = 200, show: int = 20) -> None:
    from baseline_ddqn.env import make_env

    a, b = make_env("1-1", seed=0, obs_type="pixram"), make_env("1-1", seed=0, obs_type="pixels")
    oa, _ = a.reset(seed=0)
    ob, _ = b.reset(seed=0)
    rng = np.random.default_rng(3)
    n_actions = a.action_space.n
    print(f"obs shape {oa.shape} {oa.dtype}, actions {n_actions}")
    print(" step | x_pos  y_raw  v57  1D  enemy_dx | band: x//16  y  128+2v  air  enemy")
    resets = 0
    for t in range(steps + 1):
        if oa.shape != SHAPE or oa.dtype != np.uint8:
            failures.append(f"obs step {t}: shape {oa.shape} {oa.dtype}")
            return
        if not np.array_equal(oa[:4], ob):
            failures.append(f"obs step {t}: channels 0-3 differ from the pixels obs")
        plane = oa[4]
        nums = plane_numbers(plane)
        expect = np.repeat(nums, BAND)[:, None] * np.ones((1, 84), dtype=np.uint8)
        if not (np.array_equal(plane[:N_NUMBERS * BAND], expect) and not plane[N_NUMBERS * BAND:].any()):
            failures.append(f"obs step {t}: plane is not 5 constant bands + zero rows")
        ram = a.unwrapped.ram
        if not np.array_equal(nums, ram_numbers(ram)):
            failures.append(f"obs step {t}: band numbers {nums} != ram_numbers {ram_numbers(ram)}")
        if t < show:
            f = features(ram)
            print(f" {t:4d} | {f.x:5d} {f.y:6d} {f.speed:4d} {int(ram[0x1D]):3d} {str(f.enemy_dx):>9s} | "
                  f"{nums[0]:9d} {nums[1]:3d} {nums[2]:7d} {nums[3]:4d} {nums[4]:6d}")
        if t == steps:
            break
        act = int(rng.integers(n_actions)) if rng.random() < 0.5 else 4  # often right+A+B, to move and jump
        oa, _, ta, tra, _ = a.step(act)
        ob, _, tb, trb, _ = b.step(act)
        if (ta or tra) != (tb or trb):
            failures.append(f"obs step {t}: the two envs ended differently")
            return
        if ta or tra:
            resets += 1
            oa, _ = a.reset()
            ob, _ = b.reset()
    a.close(), b.close()
    print(f"observation: {steps} steps, {resets} resets, {'OK' if not failures else 'FAILED'}")


def real_stream(n: int):
    from baseline_ddqn.env import make_env

    env = make_env("1-1", seed=0, obs_type="pixram")
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(7)
    for _ in range(n):
        act = int(rng.integers(env.action_space.n))
        nobs, r, term, trunc, _ = env.step(act)
        yield obs, act, float(r), nobs, bool(term)
        obs = nobs
        if term or trunc:
            obs, _ = env.reset()
    env.close()


def synthetic_stream(n: int, rng: np.random.Generator):
    produced = 0
    while produced < n:
        frame = rng.integers(0, 256, size=(84, 84), dtype=np.uint8)
        state = np.concatenate([np.stack([frame] * 4), rng.integers(0, 256, size=(1, 84, 84), dtype=np.uint8)])
        length = int(rng.integers(1, 6)) if rng.random() < 0.3 else int(rng.integers(6, 80))
        for step in range(length):
            f = state[3].copy() if rng.random() < 0.2 else rng.integers(0, 256, size=(84, 84), dtype=np.uint8)
            extra = state[4:].copy() if rng.random() < 0.3 else rng.integers(0, 256, size=(1, 84, 84), dtype=np.uint8)
            nxt = np.concatenate([state[1:4], f[None], extra])
            done = bool(step == length - 1 and rng.random() < 0.7)
            yield state, int(rng.integers(12)), float(rng.normal()), nxt, done
            produced += 1
            state = nxt
            if produced >= n:
                return


def compare_buffer(stream, capacity: int, tag: str) -> None:
    buf = CompactReplayBuffer(capacity, SHAPE, np.random.default_rng(5), extra=1)
    ref_rng = np.random.default_rng(5)
    naive: list[tuple] = []           # absolute index -> (state, action, reward, next, done)
    adds = batches = 0
    for tr in stream:
        buf.add(*tr)
        naive.append(tuple(np.array(x, copy=True) if isinstance(x, np.ndarray) else x for x in tr))
        adds += 1
        if adds % 3 == 0 and len(buf) >= 32:
            n_step = adds % 2 == 0
            if n_step:
                got = buf.sample_nstep(32, CPU, 3, 0.9)
            else:
                got = buf.sample(32, CPU)
            idx = ref_rng.integers(0, buf.size, size=32)
            t0 = np.array([buf._abs(int(i)) for i in idx])
            s_ref = np.stack([naive[t][0] for t in t0])
            if n_step:
                _, _, _, last = buf.nstep_targets(t0, 3, 0.9)
                n_ref = np.stack([naive[t][3] for t in last])
            else:
                n_ref = np.stack([naive[t][3] for t in t0])
            if not (np.array_equal(got[0].numpy(), s_ref) and np.array_equal(got[1].numpy(), n_ref)):
                failures.append(f"{tag}: batch {batches} ({'n-step' if n_step else 'one-step'}) after {adds} adds")
                break
            batches += 1
    for slot in range(buf.size):
        t = buf._abs(slot)
        s, nx = buf.get(slot)
        if not (np.array_equal(s, naive[t][0]) and np.array_equal(nx, naive[t][3])):
            failures.append(f"{tag}: slot {slot} differs")
            break
    print(f"{tag}: {adds} adds, {batches} batches compared, ring wrapped {adds // capacity}x, "
          f"{'OK' if not failures else 'FAILED'}")


def roundtrip() -> None:
    def feed(buf, stream, n):
        for _ in range(n):
            buf.add(*next(stream))

    ref = CompactReplayBuffer(500, SHAPE, np.random.default_rng(9), extra=1)
    feed(ref, synthetic_stream(1800, np.random.default_rng(2)), 1800)
    stream = synthetic_stream(1800, np.random.default_rng(2))
    a = CompactReplayBuffer(500, SHAPE, np.random.default_rng(9), extra=1)
    feed(a, stream, 1100)
    with tempfile.TemporaryDirectory() as d:
        meta = a.save(d)
        b = CompactReplayBuffer(500, SHAPE, np.random.default_rng(9), extra=1)
        b.load(d, meta)
        try:
            CompactReplayBuffer(500, SHAPE, np.random.default_rng(9)).load(d, meta)
            failures.append("roundtrip: an extra=1 snapshot loaded into an extra=0 buffer")
        except ValueError:
            pass
    feed(b, stream, 700)
    if any(not all(np.array_equal(x, y) for x, y in zip(ref.get(s), b.get(s))) for s in range(ref.size)):
        failures.append("roundtrip: contents differ after save/load")
    print(f"snapshot round trip with the extra channel: {'OK' if not failures else 'FAILED'}")


def check_agent() -> None:
    from baseline_ddqn.agent import DDQNAgent, DDQNConfig

    agent = DDQNAgent(SHAPE, 12, DDQNConfig(obs_type="pixram", n_step=3, dueling=True, buffer_size=100), CPU)
    w = agent.net.online[0].weight
    q = agent.net(torch.zeros((2, *SHAPE), dtype=torch.uint8))
    ok = agent.memory.extra == 1 and agent.memory.k == 4 and w.shape[1] == 5 and tuple(q.shape) == (2, 12)
    ok &= agent.cfg.to_dict().get("obs_type") == "pixram"
    if not ok:
        failures.append(f"agent: extra={agent.memory.extra} conv in={w.shape[1]} q={tuple(q.shape)}")
    print(f"agent: first conv takes {w.shape[1]} channels, buffer extra={agent.memory.extra}, "
          f"{'OK' if not failures else 'FAILED'}")


def main() -> int:
    check_observation()
    compare_buffer(synthetic_stream(6000, np.random.default_rng(1)), 1000, "replay synthetic")
    compare_buffer(real_stream(2500), 800, "replay real 1-1")
    roundtrip()
    check_agent()
    for f in failures:
        print("FAIL:", f)
    print("pixram check", "OK" if not failures else "FAILED")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
