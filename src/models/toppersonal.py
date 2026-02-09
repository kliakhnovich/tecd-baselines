from typing import Any, Dict, Optional
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torchmetrics import MetricCollection

from src.models.base import BaseRecsysModel


class TopPersonalModel(BaseRecsysModel):
    def __init__(
        self,
        target_key: str,
        vocab_size: int,
        pad_token: int = 0,
        metrics: Optional[MetricCollection] = None,
        domain_dict_path: Optional[str] = None,
        item_domain_map_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(
            pad_token=pad_token,
            vocab_size=vocab_size,
            metrics=metrics,
            domain_dict_path=domain_dict_path,
            item_domain_map_path=item_domain_map_path,
        )
        self.target_key = target_key
        self.vocab_size = vocab_size

        self._global_counts_np = np.zeros(vocab_size, dtype=np.float32)

        self.register_buffer("_device_tracker", torch.zeros(1), persistent=False)

        self._user_counts: Dict[int, Dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        self._max_global_cache: Optional[float] = None
        self._counts_updated = True

        self._dummy_param = nn.Parameter(torch.zeros(1), requires_grad=True)

        self._metrics_on_cpu = False

    @property
    def device(self) -> torch.device:
        return self._device_tracker.device

    @property
    def max_global(self) -> float:
        if self._counts_updated or self._max_global_cache is None:
            self._max_global_cache = float(self._global_counts_np.max()) + 1.0
            self._counts_updated = False
        return self._max_global_cache

    def _ensure_metrics_on_cpu(self) -> None:
        if self._metrics_on_cpu:
            return
        if self.metrics is not None:
            self.metrics = self.metrics.cpu()
        for key in self.domain_metrics:
            self.domain_metrics[key] = self.domain_metrics[key].cpu()
        self._metrics_on_cpu = True

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        batch_size = batch["user"].shape[0]
        return torch.zeros((batch_size, 1), device=self.device, dtype=torch.float32)

    def loss(self, outputs: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        data_tokens = batch["data"][self.target_key]
        users = batch["user"]
        valid_mask = data_tokens != self.pad_token

        valid_tokens = data_tokens[valid_mask].cpu().numpy()
        if len(valid_tokens) > 0:
            np.add.at(self._global_counts_np, valid_tokens, 1)
            self._global_counts_np[self.pad_token] = 0
            self._counts_updated = True

        users_np = users.cpu().numpy()
        tokens_np = data_tokens.cpu().numpy()
        mask_np = valid_mask.cpu().numpy()

        for i, user_id in enumerate(users_np):
            user_tokens = tokens_np[i, mask_np[i]]
            if len(user_tokens) == 0:
                continue

            unique_tokens, counts = np.unique(user_tokens, return_counts=True)
            user_dict = self._user_counts[int(user_id)]

            for tok, cnt in zip(unique_tokens, counts):
                tok = int(tok)
                if tok != self.pad_token:
                    user_dict[tok] += int(cnt)

        return self._dummy_param * 0.0

    def _compute_scores_numpy(self, users_np: np.ndarray) -> np.ndarray:
        batch_size = len(users_np)

        scores = np.broadcast_to(
            self._global_counts_np, (batch_size, self.vocab_size)
        ).copy()

        max_g = self.max_global

        for i, user_id in enumerate(users_np):
            user_id = int(user_id)
            if user_id in self._user_counts:
                user_items = self._user_counts[user_id]
                if user_items:
                    items = np.fromiter(user_items.keys(), dtype=np.int64)
                    counts = np.fromiter(user_items.values(), dtype=np.float32)
                    scores[i, items] += counts * max_g

        scores[:, self.pad_token] = -np.inf
        return scores

    def eval_forward(
        self, batch: Dict[str, Any], outputs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if outputs is not None:
            return outputs.contiguous()

        users_np = batch["user"].cpu().numpy()
        scores_np = self._compute_scores_numpy(users_np)

        return torch.from_numpy(scores_np).contiguous()

    def update_metric(
        self, batch: Dict[str, Any], outputs: torch.Tensor, metric: Any
    ) -> None:
        self._ensure_metrics_on_cpu()

        target_item = batch["target"][self.target_key]
        outputs_cpu = outputs if not outputs.is_cuda else outputs.cpu()
        target_cpu = target_item if not target_item.is_cuda else target_item.cpu()

        domain_token = getattr(metric, "domain_token", None)

        if domain_token is not None:
            item_domain_mask = getattr(self, f"_domain_mask_{domain_token}")
            mask_cpu = (
                item_domain_mask
                if not item_domain_mask.is_cuda
                else item_domain_mask.cpu()
            )

            masked_outputs = outputs_cpu.masked_fill(
                ~mask_cpu.unsqueeze(0), float("-inf")
            )

            target_domain = batch["target"]["domain"]
            target_domain_cpu = (
                target_domain if not target_domain.is_cuda else target_domain.cpu()
            )

            target_mask = target_domain_cpu == domain_token
            masked_target = target_cpu.masked_fill(~target_mask, self.pad_token)

            metric.update(masked_outputs, masked_target)
        else:
            metric.update(outputs_cpu, target_cpu)

    def get_metrics(self, is_train: bool = False) -> Dict[str, Any]:
        if is_train:
            return {}
        self._ensure_metrics_on_cpu()
        return super().get_metrics(is_train)

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)

        state["_global_counts"] = torch.from_numpy(self._global_counts_np)

        triplets = [
            (user_id, item_id, count)
            for user_id, items in self._user_counts.items()
            for item_id, count in items.items()
        ]

        state["_user_counts_sparse"] = (
            torch.tensor(triplets, dtype=torch.long)
            if triplets
            else torch.empty((0, 3), dtype=torch.long)
        )
        return state

    def load_state_dict(self, state_dict, *args, **kwargs):
        global_counts = state_dict.pop("_global_counts", None)
        user_counts_sparse = state_dict.pop("_user_counts_sparse", None)

        super().load_state_dict(state_dict, *args, **kwargs)

        if global_counts is not None:
            self._global_counts_np = global_counts.cpu().numpy().astype(np.float32)

        self._user_counts = defaultdict(lambda: defaultdict(int))
        if user_counts_sparse is not None and user_counts_sparse.numel() > 0:
            for user_id, item_id, count in user_counts_sparse.tolist():
                self._user_counts[int(user_id)][int(item_id)] = int(count)

        self._counts_updated = True
        self._max_global_cache = None
