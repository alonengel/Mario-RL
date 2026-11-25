"""DrQ / RAD random-shift augmentation of sampled replay batches (stage 6, --aug shift; off by default).

RandomShift(pad)(x) for a batch x of shape (B, C, H, W): replicate-pad every image by `pad` pixels
on each side, then crop a random H x W window back out (Kostrikov et al. 2020, DrQ; Laskin et al.
2020, RAD). One shift per sample, shared by its C stacked frames (the frames stay aligned in
time). Done without building the padded tensor: output pixel (i, j) of sample b is
x[b, :, clamp(i + dy_b - pad, 0, H-1), clamp(j + dx_b - pad, 0, W-1)] with dy, dx ~ U{0..2 pad},
which is exactly replicate-pad + crop (checked against F.pad(mode="replicate") in
novelty_selfcheck.py). Pure indexing, so it works on uint8 on the agent's device (GPU-side, no
host copy, deterministic) before the network's /255.

DDQNAgent.learn() applies it to s and to s' with INDEPENDENT draws (DrQ: the target is computed
on its own augmented view), only to replay batches; acting, evaluation and the stored transitions
are never augmented. Draws come from a dedicated torch.Generator on the agent's device, seeded
from the run seed (mario_common.train_perturb.derived_seed(seed, TAG_AUG)); it never touches the
global torch RNG or the agent's numpy Generator, so the sampled batches are the same as without
augmentation. Its state is saved in snapshots (state_dict / load_state_dict).
"""
from __future__ import annotations

import torch

from mario_common.train_perturb import TAG_AUG, derived_seed


class RandomShift:
    def __init__(self, pad: int, seed: int, device: torch.device) -> None:
        if pad < 1:
            raise ValueError(f"pad must be >= 1, got {pad}")
        self.pad = int(pad)
        self.device = torch.device(device)
        self.seed = derived_seed(seed, TAG_AUG)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(self.seed)
        self.calls = 0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.pad
        off = torch.randint(0, 2 * p + 1, (b, 2), generator=self.gen, device=x.device)
        rows = (off[:, 0:1] - p + torch.arange(h, device=x.device)).clamp_(0, h - 1)  # (B, H)
        cols = (off[:, 1:2] - p + torch.arange(w, device=x.device)).clamp_(0, w - 1)  # (B, W)
        bi = torch.arange(b, device=x.device).view(b, 1, 1, 1)
        ci = torch.arange(c, device=x.device).view(1, c, 1, 1)
        self.calls += 1
        return x[bi, ci, rows.view(b, 1, h, 1), cols.view(b, 1, 1, w)]

    def describe(self) -> dict:
        return {"type": "shift", "pad": self.pad, "pad_mode": "replicate", "applied_to": "replay batches (s and s')",
                "s_and_next_s": "independent shifts (DrQ)", "rng": "torch.Generator on the agent device",
                "rng_seed": self.seed}

    def state_dict(self) -> dict:
        return {"pad": self.pad, "seed": self.seed, "calls": self.calls, "gen": self.gen.get_state()}

    def load_state_dict(self, state: dict) -> None:
        if (state["pad"], state["seed"]) != (self.pad, self.seed):
            raise ValueError(f"augmentation differs: snapshot pad/seed {state['pad']}/{state['seed']}, "
                             f"now {self.pad}/{self.seed}")
        self.gen.set_state(state["gen"].cpu() if hasattr(state["gen"], "cpu") else state["gen"])
        self.calls = int(state["calls"])
