"""FastTutorialCNN: the tutorial CNN extractor with the strided convs written as BlockConv.

Idea and original code: Alon (alon/compute/fast_cnn.py = FastNatureCNN for SB3, and
alon/compute/fast_layers.py = BlockConv). Adapted here to the tutorial CNN body used by
ppo_sb3.features.TutorialCNN; BlockConv itself is imported from baseline_ddqn.net (Alon's layer,
already ported for the DDQN), so there is one copy of it in public/project/src.

Why: a convolution whose window is 2s wide and moves s pixels at a time is the same function as
"pixel_unshuffle(s) + a 2x2 stride-1 conv". AMD's MIOpen is slow at the strided form; Alon
measured on the RX 7900 XTX a learning step on 256 frames of 47 ms -> 5 ms and a whole SB3 PPO
run with 8 envs about 1.4-1.5x faster. On NVIDIA/CPU there is no speed reason to use it (CPU:
about 7% slower in a whole run), but it works everywhere, so a model trained with it can be loaded
anywhere.

Equivalence: same weights -> same outputs (checked by `python -m ppo_sb3.selftest`, also for a
whole SB3 policy). At construction SB3 re-initialises every Conv2d/Linear orthogonally; for a
BlockConv that draws an orthogonal (out, in*s*s*2*2) matrix, the same matrix size as the strided
layer's (out, in*2s*2s) but with permuted columns, so the initial weights have the same
distribution, not the same values. Checkpoints are not interchangeable between the two
(different parameter shapes): load a model with the same --fast-layers setting it was trained with.
"""
from __future__ import annotations

import torch
from gymnasium import spaces

from baseline_ddqn.net import BlockConv, to_fast_layers

from .features import FEATURES_DIM, TutorialCNN

# Indices of the two strided convs in TutorialCNN.cnn (conv 8/4 and conv 4/2)
_STRIDED = (0, 2)
# Indices of the layers that are identical in both forms (conv 3/1 and Linear 3136->512)
_SAME = (4, 7)


class FastTutorialCNN(TutorialCNN):
    """Drop-in replacement for TutorialCNN; layers 0 and 2 are BlockConv. Input: floats in [0, 1]."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = FEATURES_DIM) -> None:
        super().__init__(observation_space, features_dim)
        self.cnn = to_fast_layers(self.cnn)  # copies the strided weights, so construction is exact

    @torch.no_grad()
    def load_standard(self, standard: TutorialCNN) -> None:
        """Copy the weights of a standard TutorialCNN in place, so both give the same outputs.

        In place (load_state_dict copies into the existing tensors), so an optimizer that already
        holds these parameters stays valid.
        """
        for i in _STRIDED:
            self.cnn[i].load_state_dict(BlockConv.from_strided(standard.cnn[i]).state_dict())
        for i in _SAME:
            self.cnn[i].load_state_dict(standard.cnn[i].state_dict())


@torch.no_grad()
def load_standard_policy(fast_policy, standard_policy) -> None:
    """Make an SB3 ActorCriticPolicy with FastTutorialCNN compute exactly what `standard_policy` does.

    Copies the shared features extractor (converted) and the heads. Assumes the train.py layout:
    shared extractor, net_arch=[] (so mlp_extractor has no parameters).
    """
    if not isinstance(fast_policy.features_extractor, FastTutorialCNN):
        raise TypeError("fast_policy must use FastTutorialCNN")
    fast_policy.features_extractor.load_standard(standard_policy.features_extractor)
    fast_policy.mlp_extractor.load_state_dict(standard_policy.mlp_extractor.state_dict())
    fast_policy.action_net.load_state_dict(standard_policy.action_net.state_dict())
    fast_policy.value_net.load_state_dict(standard_policy.value_net.state_dict())
