from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torchmetrics import MetricCollection

from src.models.base import BaseRecsysModel


class TopPopModel(BaseRecsysModel):
    """Global popularity baseline model.

    During training: accumulates token frequency statistics from data sequences.
    During evaluation: returns log-frequencies as logits for ranking.

    This model has no learnable parameters - it simply counts token occurrences.
    """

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

        self.counts = nn.Parameter(torch.zeros((vocab_size,), dtype=torch.float32))

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Return popularity counts for ranking.

        Returns:
            counts: [batch_size, vocab_size]
        """

        batch_size = batch["data"][self.target_key].shape[0]
        counts = self.counts.unsqueeze(0).expand(batch_size, -1)
        return counts

    def loss(self, outputs: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        data_tokens = batch["data"][self.target_key]
        valid_mask = data_tokens != self.pad_token
        valid_tokens = data_tokens[valid_mask]

        if valid_tokens.numel() > 0:
            with torch.no_grad():
                inc = (
                    torch.bincount(valid_tokens.flatten(), minlength=self.vocab_size)
                    .to(self.counts.device)
                    .to(self.counts.dtype)
                )
                inc[self.pad_token] = 0
                self.counts.data.add_(inc)

        return torch.tensor(0.0, requires_grad=True)

    def eval_forward(
        self, batch: Dict[str, Any], outputs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Return counts for next-item prediction.

        Uses contiguous() to materialize the expanded tensor once,
        avoiding repeated materialization in update_metric.
        """
        if outputs is not None:
            return outputs.contiguous()
        return self.forward(batch).contiguous()
