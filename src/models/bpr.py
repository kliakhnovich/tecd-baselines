from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torchmetrics import MetricCollection

from src.models.base import BaseRecsysModel


class BPRModel(BaseRecsysModel):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        target_key: str,
        pad_token: int = 0,
        num_negatives: int = 1,
        embeds_init_std: float = 1.0,
        metrics: Optional[MetricCollection] = None,
        domain_dict_path: Optional[str] = None,
        item_domain_map_path: Optional[str] = None,
        ignore_tokens_in_loss: Optional[Dict[str, List[int]]] = None,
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
        self.num_negatives = num_negatives

        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.item_emb = nn.Embedding(num_items, embedding_dim)

        nn.init.normal_(self.user_emb.weight, std=embeds_init_std)
        nn.init.normal_(self.item_emb.weight, std=embeds_init_std)

        ignore_tokens = {}
        if ignore_tokens_in_loss:
            for key, val in ignore_tokens_in_loss.items():
                if val:
                    tensor = torch.tensor(val, dtype=torch.int64)
                    ignore_tokens[key] = nn.Parameter(tensor, requires_grad=False)
        self.ignore_tokens_in_loss = nn.ParameterDict(ignore_tokens)

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Return user embeddings instead of full logits to save memory."""
        users = batch["user"].long()
        u = self.user_emb(users)
        return u

    def _get_valid_mask(
        self, batch: Dict[str, Any], targets: torch.Tensor
    ) -> torch.Tensor:
        """Create mask excluding pad tokens and any tokens specified in ignore_tokens_in_loss."""
        valid_mask = targets != self.pad_token

        for key, val in self.ignore_tokens_in_loss.items():
            if key in batch["data"]:
                valid_mask = valid_mask & ~torch.isin(batch["data"][key], val.data)
        return valid_mask

    def loss(self, outputs: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        targets = batch["data"][self.target_key].long()
        valid_mask = self._get_valid_mask(batch, targets)

        targets = batch["data"][self.target_key]

        batch_size, seq_len = targets.shape

        user_emb_expanded = outputs.unsqueeze(1).expand(-1, seq_len, -1)

        u = user_emb_expanded[valid_mask]
        pos_items = targets[valid_mask].reshape(-1)

        i_pos = self.item_emb(pos_items)
        pos_scores = (u * i_pos).sum(dim=-1)

        num_pairs = pos_scores.size(0)
        device = outputs.device

        neg_items = torch.randint(
            low=1,
            high=self.num_items,
            size=(num_pairs,),
            device=device,
        )

        collision = neg_items == pos_items
        neg_items = torch.where(collision, (neg_items + 1) % self.num_items, neg_items)
        neg_items = torch.clamp(neg_items, min=1)

        i_neg = self.item_emb(neg_items)
        neg_scores = (u * i_neg).sum(dim=-1)

        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()

        if not valid_mask.any():
            return loss * 0.0

        return loss

    def eval_forward(
        self, batch: Dict[str, Any], outputs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute full logits only during evaluation."""
        if outputs is None:
            outputs = self.forward(batch)
        return outputs @ self.item_emb.weight.T
