from typing import Any, Dict, Optional
import os
import polars as pl
import torch
import torch.nn as nn
from composer.models import ComposerModel
from torchmetrics import MetricCollection


class BaseRecsysModel(ComposerModel):
    """Base class for all recommendation models with domain-aware metrics.

    Provides common functionality:
    - eval_forward: standard evaluation forward pass
    - get_metrics: returns both overall and per-domain metrics
    - update_metric: updates metrics with domain masking support
    - _init_domain_metrics: initializes per-domain metric collections
    - _init_item_domain_map: initializes item-to-domain mapping for prediction masking
    """

    target_key: str
    pad_token: int
    metrics: Optional[MetricCollection]
    domain_metrics: nn.ModuleDict
    domain_names: Dict[int, str]

    def __init__(
        self,
        pad_token: int,
        vocab_size: int,
        metrics: Optional[MetricCollection] = None,
        domain_dict_path: Optional[str] = None,
        item_domain_map_path: Optional[str] = None,
    ) -> None:
        """Initialize base model with metrics and domain masking.

        Args:
            pad_token: Token used for padding
            vocab_size: Size of item vocabulary
            metrics: MetricCollection for evaluation
            domain_dict_path: Path to domain_dict.parquet
            item_domain_map_path: Path to items_encoded.parquet
        """
        super().__init__()
        self.pad_token = pad_token
        self.metrics = metrics
        self._init_domain_metrics(domain_dict_path, metrics)
        self._init_item_domain_map(item_domain_map_path, vocab_size)
        self._cache_domain_masks()

    def _init_item_domain_map(
        self,
        item_domain_map_path: Optional[str],
        vocab_size: int,
    ) -> None:
        """Initialize item-to-domain mapping for prediction masking.

        Creates a buffer mapping each item_token to its domain_token.
        Items not in the mapping (e.g., PAD, UNK) get pad_token as domain.

        Args:
            item_domain_map_path: Path to items_encoded.parquet with [item_token, domain_token]
            vocab_size: Size of item vocabulary
        """
        item_domain_map = torch.full((vocab_size,), self.pad_token, dtype=torch.long)

        if item_domain_map_path is not None:
            items_df = pl.read_parquet(item_domain_map_path)
            item_tokens = torch.from_numpy(items_df["item_token"].to_numpy()).long()
            domain_tokens = torch.from_numpy(items_df["domain_token"].to_numpy()).long()
            item_domain_map[item_tokens] = domain_tokens

        self.register_buffer("item_domain_map", item_domain_map)

    def _cache_domain_masks(self) -> None:
        """Pre-compute and cache item masks for each domain.

        Called after _init_domain_metrics and _init_item_domain_map.
        Caches boolean masks to avoid recomputing them every batch.
        """
        for domain_token_str in self.domain_metrics.keys():
            domain_token = int(domain_token_str)
            mask = (self.item_domain_map == domain_token)
            self.register_buffer(f"_domain_mask_{domain_token}", mask)

    def _init_domain_metrics(
        self,
        domain_dict_path: Optional[str],
        base_metrics: Optional[MetricCollection],
    ) -> None:
        """Initialize per-domain metrics by cloning base metrics.

        Args:
            domain_dict_path: Path to domain_dict.parquet with columns [domain, domain_token]
            base_metrics: MetricCollection to clone for each domain
        """
        self.domain_metrics = nn.ModuleDict()
        self.domain_names = {}

        if domain_dict_path is None or base_metrics is None:
            return

        domain_df = pl.read_parquet(domain_dict_path)

        for row in domain_df.iter_rows(named=True):
            domain_name: str = row["domain"]
            domain_token: int = row["domain_token"]

            self.domain_names[domain_token] = domain_name
            cloned = base_metrics.clone(prefix=f"{domain_name}/")

            for m in cloned.values():
                m.domain_token = domain_token

            self.domain_metrics[str(domain_token)] = cloned

    def eval_forward(
        self,
        batch: Dict[str, Any],
        outputs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Standard evaluation forward pass."""
        if outputs is not None:
            return outputs
        return self.forward(batch)

    def get_metrics(self, is_train: bool = False) -> Dict[str, Any]:
        """Return all metrics (overall + per-domain) for evaluation."""
        if is_train:
            return {}

        all_metrics: Dict[str, Any] = {}

        if self.metrics is not None:
            all_metrics.update(self.metrics)

        for domain_metric in self.domain_metrics.values():
            all_metrics.update(domain_metric)

        return all_metrics

    def update_metric(
        self,
        batch: Dict[str, Any],
        outputs: torch.Tensor,
        metric: Any
    ) -> None:
        """Update metrics with predictions and targets.

        For domain metrics:
        - Predictions for items outside the domain are masked to -inf
        - Targets from other domains are masked to pad_token
        """
        target_item = batch["target"][self.target_key]

        domain_token = getattr(metric, 'domain_token', None)

        if domain_token is not None:
            item_domain_mask = getattr(self, f"_domain_mask_{domain_token}")
            masked_outputs = outputs.masked_fill(~item_domain_mask.unsqueeze(0), float('-inf'))

            target_domain = batch["target"]["domain"]
            target_mask = (target_domain == domain_token)
            masked_target = target_item.masked_fill(~target_mask, self.pad_token)

            metric.update(masked_outputs, masked_target)
        else:
            metric.update(outputs, target_item)


    def load_weights(
        self,
        checkpoint_path: str,
        map_location: str = "cpu",
        weights_only: bool = False, 
    ) -> None:

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file {checkpoint_path} not found")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=map_location,
            weights_only=weights_only 
        )

        state_dict = checkpoint.get("state_dict", checkpoint)
        self.load_state_dict(state_dict)
        print(f"Weights successfully loaded from {checkpoint_path}")
