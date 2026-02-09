from typing import Any, Dict, Optional

import implicit
import numpy as np
import torch
import torch.nn as nn
from composer import Callback, Logger, State
from scipy.sparse import coo_matrix, csr_matrix
from torchmetrics import MetricCollection

from src.models.base import BaseRecsysModel


class AlsUpdateCallback(Callback):
    def epoch_end(self, state: State, logger: Logger) -> None:
        state.model.fit_als()
        return super().epoch_end(state, logger)


class ImplicitALSModel(BaseRecsysModel):
    """Alternating Least Squares model.

    Use AlsUpdateCallback to trigger ALS updates at epoch end.
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        target_key: str,
        num_steps: int,
        pad_token: int = 0,
        reg: float = 0.01,
        alpha: float = 1.0,
        metrics: Optional[MetricCollection] = None,
        domain_dict_path: Optional[str] = None,
        item_domain_map_path: Optional[str] = None,
        ignore_tokens_in_loss: Optional[dict[str, int]] = {},
    ) -> None:
        super().__init__(
            pad_token=pad_token,
            vocab_size=num_items,
            metrics=metrics,
            domain_dict_path=domain_dict_path,
            item_domain_map_path=item_domain_map_path,
        )
        self.num_users = num_users
        self.num_items = num_items
        self.target_key = target_key
        self.reg = reg
        self.num_steps = num_steps
        self._update_users = True
        self.alpha = alpha

        ignore_tokens = {}
        for key, val in ignore_tokens_in_loss.items():
            if val:
                tensor = torch.tensor(val, dtype=torch.int64)
                ignore_tokens[key] = nn.Parameter(tensor, requires_grad=False)
        self.ignore_tokens_in_loss = nn.ParameterDict(ignore_tokens)

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        interaction_indices = torch.empty((2, 0), dtype=torch.long)
        interaction_values = torch.empty((0,), dtype=torch.float32)
        self.register_buffer("_interaction_indices", interaction_indices)
        self.register_buffer("_interaction_values", interaction_values)

        self.als = implicit.als.AlternatingLeastSquares(
            factors=embedding_dim,
            regularization=self.reg,
            alpha=self.alpha,
            iterations=self.num_steps,
        )

    def fit_als(self) -> None:
        if self._interaction_indices.numel() == 0:
            return
        indices = self._interaction_indices.cpu().numpy()
        interaction_coo = coo_matrix(
            (
                self._interaction_values.cpu().numpy().astype(np.float32), 
                (indices[0].astype(np.int64), indices[1].astype(np.int64))
            ), 
            shape=(self.num_users, self.num_items)
            )
        user_item_csr: csr_matrix = interaction_coo.tocsr()

        self.als.fit(user_item_csr, show_progress=False)
        als = self.als
        if hasattr(self.als, "to_cpu"):
            als = self.als.to_cpu()

        user_factors_t = torch.from_numpy(als.user_factors).to(self.user_embedding.weight.device).to(self.user_embedding.weight.dtype)
        item_factors_t = torch.from_numpy(als.item_factors).to(self.item_embedding.weight.device).to(self.item_embedding.weight.dtype)

        with torch.no_grad():
            if user_factors_t.shape == self.user_embedding.weight.shape:
                self.user_embedding.weight.copy_(user_factors_t)
            if item_factors_t.shape == self.item_embedding.weight.shape:
                self.item_embedding.weight.copy_(item_factors_t)

        device_for_indices = self._interaction_indices.device
        device_for_values = self._interaction_values.device
        self._interaction_indices = torch.empty((2, 0), dtype=torch.long, device=device_for_indices)
        self._interaction_values = torch.empty((0,), dtype=torch.float32, device=device_for_values)

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        users = batch["user"].long()
        targets = batch["data"][self.target_key].long()

        valid_mask = torch.ones_like(targets, dtype=torch.bool)
        for key, val in self.ignore_tokens_in_loss.items():
            valid_mask &= ~torch.isin(batch["data"][key], val.data)

        if self.training and valid_mask.any():
            expanded_users = users.unsqueeze(1).expand_as(targets)
            user_indices = expanded_users[valid_mask].reshape(-1)
            target_indices = targets[valid_mask].reshape(-1)
            new_indices = torch.stack((user_indices, target_indices)).to(self._interaction_indices.device)
            new_values = torch.ones(
                target_indices.shape[0],
                dtype=torch.float32,
                device=self._interaction_values.device,
            )

            if self._interaction_indices.numel() == 0:
                self._interaction_indices = new_indices
                self._interaction_values = new_values
            else:
                self._interaction_indices = torch.cat((self._interaction_indices, new_indices), dim=1)
                self._interaction_values = torch.cat((self._interaction_values, new_values), dim=0)

        user_factors = self.user_embedding(users)
        logits = user_factors @ self.item_embedding.weight.T
        return logits

    def loss(self, outputs: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        return outputs.sum() * 0.0
