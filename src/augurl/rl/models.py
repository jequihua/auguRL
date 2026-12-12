"""Raster-context and unit-scoring policies with value functions."""

import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from torch import nn


class RasterContextModule(TorchRLModule, ValueFunctionAPI):
    """A policy and value model with one action per raster cell.

    Two convolutions give each cell local context. The policy scores each
    cell using its encoded features and the global vector. The value head
    uses the mean across cells and the global vector. A signed logarithmic
    transform precedes conversion to the network's numeric type.

    The score of the cell at row-major position i is the score of action
    i, so a unit that action i can choose must be that cell. The
    environment of a training configured by `build_training_config`
    refuses a problem in which such a unit is another cell.

    `model_config["hidden"]` sets the width of the convolutions and heads
    (default 32). Inference, exploration and training all mask unavailable
    actions and invalid units. Do not sample from a terminal observation.
    """

    def setup(self):
        """Build the convolutional encoder and the policy and value heads."""
        channels, height, width = self.observation_space["raster"].shape
        cells = height * width
        if (
            self.action_space.n != cells
            or self.observation_space["action_mask"].shape != (cells,)
            or self.observation_space["unit_valid_mask"].shape != (cells,)
        ):
            raise ValueError("RasterContextModule requires one action and mask entry per cell")
        hidden = self.model_config.get("hidden", 32)
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden <= 0:
            raise ValueError("hidden must be a positive integer")
        global_size = self.observation_space["global"].shape[0]
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.ReLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(hidden + global_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden + global_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def _features(self, observation):
        dtype = self.encoder[0].weight.dtype
        raster = observation["raster"]
        glob = observation["global"]
        raster = (raster.sign() * raster.abs().log1p()).to(dtype=dtype)
        glob = (glob.sign() * glob.abs().log1p()).to(dtype=dtype)
        return self.encoder(raster).flatten(start_dim=2).transpose(1, 2), glob

    def _forward(self, batch, **kwargs):
        observation = batch[Columns.OBS]
        cells, glob = self._features(observation)
        context = glob.unsqueeze(1).expand(-1, cells.shape[1], -1)
        raw = self.policy_head(torch.cat((cells, context), dim=-1)).squeeze(-1)
        legal = (observation["action_mask"] > 0) & (observation["unit_valid_mask"] > 0)
        logits = raw.masked_fill(~legal, torch.finfo(raw.dtype).min)
        return {Columns.ACTION_DIST_INPUTS: logits}

    def compute_values(self, batch, embeddings=None):
        """Estimate the value of each raster observation in a batch.

        Parameters
        ----------
        batch : dict
            RLlib batch with raster layers and global features in `Columns.OBS`.
        embeddings : tensor or None
            Optional RLlib argument. The model computes features from the
            observations in `batch`.

        Returns
        -------
        torch.Tensor
            One estimated value per observation.
        """
        cells, glob = self._features(batch[Columns.OBS])
        return self.value_head(torch.cat((cells.mean(dim=1), glob), dim=-1)).squeeze(-1)


class UnitScorerModule(TorchRLModule, ValueFunctionAPI):
    """A policy and value model with one action per unit row.

    A shared encoder combines each row with global features. The policy
    scores each row using both its encoding and the mean encoding of the
    real rows. Selected or unaffordable units contribute to the mean.
    Padding is excluded. The value head uses that mean and the global
    features. A signed logarithmic transform precedes conversion to the
    network's numeric type.

    `model_config["hidden"]` sets the encoder and head width (default 64).
    Inference, exploration and training all mask unavailable actions and
    invalid units. Do not sample from a terminal observation.
    """

    def setup(self):
        """Build the shared unit encoder and the policy and value heads."""
        units, features = self.observation_space["units"].shape
        if (
            self.action_space.n != units
            or self.observation_space["action_mask"].shape != (units,)
            or self.observation_space["unit_valid_mask"].shape != (units,)
        ):
            raise ValueError("UnitScorerModule requires one action and mask entry per unit")
        hidden = self.model_config.get("hidden", 64)
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden <= 0:
            raise ValueError("hidden must be a positive integer")
        global_size = self.observation_space["global"].shape[0]
        self.encoder = nn.Sequential(
            nn.Linear(features + global_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden + global_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def _features(self, observation):
        dtype = self.encoder[0].weight.dtype
        units, glob = observation["units"], observation["global"]
        units = (units.sign() * units.abs().log1p()).to(dtype=dtype)
        glob = (glob.sign() * glob.abs().log1p()).to(dtype=dtype)
        context = glob.unsqueeze(-2).expand(*units.shape[:-1], glob.shape[-1])
        rows = self.encoder(torch.cat((units, context), dim=-1))
        valid = observation["unit_valid_mask"] > 0
        pooled = rows.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=-2)
        pooled = pooled / valid.sum(dim=-1, keepdim=True).clamp(min=1)
        return rows, pooled, glob

    def _forward(self, batch, **kwargs):
        observation = batch[Columns.OBS]
        rows, pooled, _ = self._features(observation)
        context = pooled.unsqueeze(-2).expand_as(rows)
        raw = self.policy_head(torch.cat((rows, context), dim=-1)).squeeze(-1)
        legal = (observation["action_mask"] > 0) & (observation["unit_valid_mask"] > 0)
        return {Columns.ACTION_DIST_INPUTS: raw.masked_fill(~legal, torch.finfo(raw.dtype).min)}

    def compute_values(self, batch, embeddings=None):
        """Estimate the value of each unit observation in a batch.

        Parameters
        ----------
        batch : dict
            RLlib batch containing unit rows, global features and the real-unit
            mask in `Columns.OBS`.
        embeddings : tensor or None
            Optional RLlib argument. The model computes features from the
            observations in `batch`.

        Returns
        -------
        torch.Tensor
            One estimated value per observation, including terminal observations.
        """
        _, pooled, glob = self._features(batch[Columns.OBS])
        return self.value_head(torch.cat((pooled, glob), dim=-1)).squeeze(-1)
