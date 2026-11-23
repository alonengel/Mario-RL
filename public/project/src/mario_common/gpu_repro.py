"""Reproducible runs on AMD GPUs (ROCm): fix MIOpen's kernel choice. Imported first by mario_common.

By default MIOpen picks some convolution kernels by timing them the first time a process uses a
shape. For the batch-1 forward pass (DDQN's greedy action, the evaluators) several kernels are about
equally fast, so different processes rounded differently: by up to 1e-4 on Q-values around 15. A
DDQN run then split from its same-seed rerun wherever two Q-values almost tied, even with
--deterministic (RX 7900 XTX, 2026-11-23: every pair of 1M runs split, between 88k and 148k).
MIOPEN_FIND_MODE=FAST picks kernels by rule instead: four processes gave bit-identical Q-values, at
the same speed. The batch-32 training pass was already the same in every process.

Every trainer and evaluator imports mario_common before its first convolution, and MIOpen reads the
variable then, so setting it here is enough (checked: set after `import torch` and a GPU op, it
still works). A MIOPEN_FIND_MODE already set in the environment wins. No effect on NVIDIA or CPU.
"""
import os

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
