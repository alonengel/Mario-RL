"""The tutorial CNN as a Stable-Baselines3 features extractor.

    input (4, 84, 84) -> conv 32/8/4 -> ReLU -> conv 64/4/2 -> ReLU -> conv 64/3/1 -> ReLU
                      -> flatten 3136 -> Linear 512 -> ReLU            (= features, 512)

It is baseline_ddqn.net.build_cnn without its last Linear (the Q head), so DDQN and PPO have the
same body. The layer shapes are the same as SB3's NatureCNN; the code path is ours.

Image handling, done once and in one place:
- The env gives channel-first uint8 (4, 84, 84). SB3 only wraps a VecTransposeImage around
  channel-LAST images (it calls the smallest dimension the channel axis), so nothing is
  transposed. train.py asserts this.
- SB3's policy divides image observations by 255 (normalize_images=True, the default) BEFORE the
  features extractor. So this extractor receives floats in [0, 1] and must NOT divide again
  (unlike baseline_ddqn.net.MarioNet, which gets the raw uint8 and divides itself).
- With a custom extractor SB3 would add two 64-unit hidden layers per head; train.py passes
  net_arch=[] so the heads sit directly on the 512 features (as with NatureCNN).
"""
from __future__ import annotations

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from baseline_ddqn.net import build_cnn
from object_grid.net import build_grid_net, is_grid_shape
from state_encoder.models import CODE_DIM, FrozenCode, load_encoder_file, tensors_sha256

FEATURES_DIM = 512  # fixed by the tutorial CNN


class TutorialCNN(BaseFeaturesExtractor):
    """The tutorial CNN body (all layers up to the 512 ReLU). Input: floats in [0, 1]."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = FEATURES_DIM) -> None:
        if features_dim != FEATURES_DIM:
            raise ValueError(f"the tutorial CNN has {FEATURES_DIM} features, got features_dim={features_dim}")
        shape = tuple(observation_space.shape)
        if len(shape) != 3 or shape[1:] != (84, 84):
            raise ValueError(f"expecting channel-first (C, 84, 84) observations, got {shape}")
        super().__init__(observation_space, features_dim)
        # build_cnn(...)[:-1] drops the final Linear(512, n_actions); slicing keeps nn.Sequential
        self.cnn: nn.Sequential = build_cnn(shape[0], n_actions=1)[:-1]

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.cnn(observations)


class GridCNN(BaseFeaturesExtractor):
    """The object-grid body (object_grid.net; --obs-type grid). Input: class ids 0..3, NOT divided by
    255 (train.py passes normalize_images=False)."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = FEATURES_DIM) -> None:
        if features_dim != FEATURES_DIM:
            raise ValueError(f"the grid net has {FEATURES_DIM} features, got features_dim={features_dim}")
        shape = tuple(observation_space.shape)
        if not is_grid_shape(shape):
            raise ValueError(f"expecting (C, 13, 16) object-grid observations, got {shape}")
        super().__init__(observation_space, features_dim)
        self.cnn: nn.Sequential = build_grid_net(shape[0], n_actions=1)[:-1]

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.cnn(observations)


class FrozenEncoderMLP(BaseFeaturesExtractor):
    """Stage 7 (B2, train.py --encoder): frozen 32-number state code -> 256 ReLU -> 256 ReLU (features).

    Input: floats in [0, 1], like TutorialCNN. The code (state_encoder.models.FrozenCode) lives in
    buffers: never in the optimizer, always in the saved checkpoint, so PPO.load needs no encoder file.
    """

    HIDDEN = 256

    def __init__(self, observation_space: spaces.Box) -> None:
        if tuple(observation_space.shape) != (4, 84, 84):
            raise ValueError(f"expecting (4, 84, 84) observations, got {observation_space.shape}")
        super().__init__(observation_space, self.HIDDEN)
        self.code = FrozenCode()
        self.mlp = nn.Sequential(nn.Linear(CODE_DIM, self.HIDDEN), nn.ReLU(),
                                 nn.Linear(self.HIDDEN, self.HIDDEN), nn.ReLU())

    def load_encoder(self, path) -> dict:
        """Copy an encoder file into the buffers; returns the file's contents."""
        blob = load_encoder_file(path)
        self.code.load(blob)
        return blob

    def encoder_sha256(self) -> str:
        """Hash of the frozen weights (encoder + standardisation) as they are now."""
        return tensors_sha256(self.code.state_dict())

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.code(observations))
