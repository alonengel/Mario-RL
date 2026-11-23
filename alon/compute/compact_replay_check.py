"""Check that CompactReplayBuffer is a bit-for-bit drop-in for baseline_ddqn.agent.ReplayBuffer.

Both buffers get the same transitions and identical numpy Generators. After every few adds both
draw a batch, and every tensor must be equal. Every 1,000 adds every stored transition is compared.

1. Synthetic stream, capacity 1,000, 12,000 transitions (12 trips around the ring): episodes of
   1-5 steps and longer, frozen screens (the same frame again and again), episodes cut without
   `done`, and resets whose stack equals the previous next_state.
2. Real SuperMarioBros-1-1 frames from make_env(), random actions, capacity 3,000, 9,000 steps.
3. Snapshot (PR #7's resume interface): save at several cuts (mid-episode, before and after the
   ring wraps), load into a fresh buffer, continue; every later batch and the final contents must
   equal an uncut run. A snapshot of the original buffer must be refused.
4. Size and speed: the compact buffer filled to 100k; sampling time of both buffers.

usage: python compact_replay_check.py   (with public/project/src of PR #4 on PYTHONPATH)
Exit code 0 only if every comparison matched.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compact_replay import CompactReplayBuffer  # noqa: E402
from baseline_ddqn.agent import ReplayBuffer  # noqa: E402

K, HW, CPU = 4, (84, 84), torch.device("cpu")
failures: list[str] = []


def synthetic(n: int, rng: np.random.Generator, short_frac: float = 0.3, long_max: int = 120):
    produced, prev_next = 0, None
    while produced < n:
        if prev_next is not None and np.all(prev_next == prev_next[0]) and rng.random() < 0.5:
            state = prev_next.copy()  # a reset whose stack equals the previous next_state
        else:
            f0 = rng.integers(0, 256, size=HW, dtype=np.uint8)
            state = np.stack([f0] * K)
        length = int(rng.integers(1, 6)) if rng.random() < short_frac else int(rng.integers(6, long_max))
        frozen = rng.random() < 0.15
        for step in range(length):
            if frozen or rng.random() < 0.1:
                f = state[-1].copy()
            else:
                f = rng.integers(0, 256, size=HW, dtype=np.uint8)
            next_state = np.concatenate([state[1:], f[None]])
            done = bool(step == length - 1 and rng.random() < 0.7)
            yield state, int(rng.integers(2)), float(rng.normal()), next_state, done
            produced += 1
            prev_next = state = next_state
            if produced >= n:
                return


def real_env(n: int):
    from baseline_ddqn.env import make_env
    env = make_env("1-1", seed=0)
    obs, _ = env.reset(seed=0)
    arng = np.random.default_rng(7)
    for _ in range(n):
        a = int(arng.integers(2))
        nobs, r, term, trunc, _ = env.step(a)
        yield obs, a, float(r), nobs, bool(term)
        obs = nobs
        if term or trunc:
            obs, _ = env.reset()
    env.close()


def full_scan(a: ReplayBuffer, b: CompactReplayBuffer, tag: str) -> None:
    if (a.size, a.pos) != (b.size, b.pos):
        failures.append(f"{tag}: size/pos {(a.size, a.pos)} vs {(b.size, b.pos)}")
        return
    for name in ("actions", "rewards", "dones"):
        if not np.array_equal(getattr(a, name)[:a.size], getattr(b, name)[:b.size]):
            failures.append(f"{tag}: {name} differ")
    for slot in range(a.size):
        c, k = a._slot(slot)
        s_a = a._states[c][k]
        n_a = np.concatenate([s_a[1:], a._next_frames[c][k][None]], axis=0)
        s_b, n_b = b.get(slot)
        if not (np.array_equal(s_a, s_b) and np.array_equal(n_a, n_b)):
            failures.append(f"{tag}: slot {slot} differs")
            return


def compare(stream, capacity: int, tag: str, sample_every: int = 3) -> tuple[int, int]:
    a = ReplayBuffer(capacity, (K, *HW), np.random.default_rng(123))
    b = CompactReplayBuffer(capacity, (K, *HW), np.random.default_rng(123))
    adds = batches = 0
    for state, act, rew, nxt, done in stream:
        a.add(state, act, rew, nxt, done)
        b.add(state, act, rew, nxt, done)
        adds += 1
        if adds % sample_every == 0 and len(a) >= 32:
            ta, tb = a.sample(32, CPU), b.sample(32, CPU)
            batches += 1
            if not all(torch.equal(x, y) for x, y in zip(ta, tb)):
                failures.append(f"{tag}: batch {batches} (after {adds} adds) differs")
                break
        if adds % 1000 == 0:
            full_scan(a, b, f"{tag} @{adds}")
        if failures:
            break
    full_scan(a, b, f"{tag} end")
    print(f"{tag}: {adds} adds, {batches} batches compared, ring wrapped {adds // capacity}x, "
          f"episode-start stacks kept {len(b._starts)}, {'OK' if not failures else 'FAILED'}")
    return adds, batches


def feed(buf: CompactReplayBuffer, stream, start: int, stop: int, batches: dict, sample_every: int = 3) -> None:
    """Add transitions start..stop-1 of `stream` (an iterator already at `start`); sample like compare()."""
    for i in range(start, stop):
        buf.add(*next(stream))
        if (i + 1) % sample_every == 0 and len(buf) >= 32:
            batches[i + 1] = buf.sample(32, CPU)


def roundtrip(make_stream, n: int, capacity: int, cuts: list[int], tag: str) -> None:
    """Save at each cut, load into a fresh buffer (its Generator restored in place, as DDQNAgent does in
    PR #7), continue, and require every later batch and the final contents to equal an uncut run."""
    import tempfile

    ref_batches: dict = {}
    ref = CompactReplayBuffer(capacity, (K, *HW), np.random.default_rng(321))
    feed(ref, make_stream(), 0, n, ref_batches)
    for cut in cuts:
        stream, before = make_stream(), {}
        a = CompactReplayBuffer(capacity, (K, *HW), np.random.default_rng(321))
        feed(a, stream, 0, cut, before)
        with tempfile.TemporaryDirectory() as d:
            meta = a.save(d)
            rng = np.random.default_rng(999)               # a fresh process: different Generator ...
            rng.bit_generator.state = a.rng.bit_generator.state  # ... restored in place
            b = CompactReplayBuffer(capacity, (K, *HW), rng)
            b.load(d, meta)
        after: dict = {}
        feed(b, stream, cut, n, after)
        bad = [s for s in after if not all(torch.equal(x, y) for x, y in zip(after[s], ref_batches[s]))]
        if bad:
            failures.append(f"{tag} cut {cut}: batch after {bad[0]} adds differs")
        for slot in range(ref.size):
            if not all(np.array_equal(x, y) for x, y in zip(ref.get(slot), b.get(slot))):
                failures.append(f"{tag} cut {cut}: slot {slot} differs at the end")
                break
        if (b.pos, b.size, b.n_added, len(b._starts)) != (ref.pos, ref.size, ref.n_added, len(ref._starts)):
            failures.append(f"{tag} cut {cut}: counters differ at the end")
        print(f"{tag}: save/load at {cut} of {n} adds (ring wrapped {cut // capacity}x before the cut), "
              f"{len(after)} later batches compared, {'OK' if not failures else 'FAILED'}")
    try:  # a snapshot of the original ReplayBuffer (no "kind") must be refused, not misread
        CompactReplayBuffer(capacity, (K, *HW), np.random.default_rng(0)).load(".", {"capacity": capacity})
        failures.append(f"{tag}: a non-compact snapshot was not refused")
    except ValueError:
        pass


def main() -> int:
    t0 = time.perf_counter()
    compare(synthetic(12_000, np.random.default_rng(1)), 1_000, "synthetic")
    if not failures:
        compare(real_env(9_000), 3_000, "real 1-1")
    if not failures:
        roundtrip(lambda: synthetic(4_000, np.random.default_rng(11)), 4_000, 1_000, [1, 500, 1_700, 2_951],
                  "synthetic")
    if not failures:
        roundtrip(lambda: real_env(3_000), 3_000, 1_000, [1_234, 2_500], "real 1-1")

    # size and speed
    b = CompactReplayBuffer(100_000, (K, *HW), np.random.default_rng(5))
    for tr in synthetic(100_000, np.random.default_rng(2), short_frac=0.0, long_max=400):
        b.add(*tr)
    orig_bytes = 100_000 * (K + 1) * HW[0] * HW[1] + 100_000 * (8 + 4 + 1)
    print(f"size at 100k: compact {b.nbytes() / 2**30:.2f} GiB vs original {orig_bytes / 2**30:.2f} GiB "
          f"({len(b._starts)} episode-start stacks)")
    t = time.perf_counter()
    for _ in range(2000):
        b.sample(32, CPU)
    t_b = (time.perf_counter() - t) / 2000 * 1e6
    a = ReplayBuffer(20_000, (K, *HW), np.random.default_rng(5))
    for tr in synthetic(20_000, np.random.default_rng(3), short_frac=0.0, long_max=400):
        a.add(*tr)
    t = time.perf_counter()
    for _ in range(2000):
        a.sample(32, CPU)
    t_a = (time.perf_counter() - t) / 2000 * 1e6
    print(f"sample(32) on cpu: compact {t_b:.0f} us, original {t_a:.0f} us")

    print(f"total {time.perf_counter() - t0:.0f} s")
    for f in failures:
        print("FAIL:", f)
    print("compact replay check", "OK" if not failures else "FAILED")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
