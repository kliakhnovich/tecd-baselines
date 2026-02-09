from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torchmetrics import MetricCollection

from src.models.base import BaseRecsysModel


class NCFModel(BaseRecsysModel):
    """Neural Collaborative Filtering (NeuMF) with BCE loss.

    Combines GMF (element-wise product) and MLP branches.
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        mlp_layers: List[int],
        target_key: str,
        pad_token: int = 0,
        num_negatives: int = 4,
        dropout: float = 0.0,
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
        self.embedding_dim = embedding_dim
        self.mlp_layers = mlp_layers

        # GMF branch embeddings
        self.user_emb_gmf = nn.Embedding(num_users, embedding_dim)
        self.item_emb_gmf = nn.Embedding(num_items, embedding_dim)

        # MLP branch embeddings (first layer size / 2 for concat)
        mlp_emb_dim = mlp_layers[0] // 2
        self.mlp_emb_dim = mlp_emb_dim
        self.user_emb_mlp = nn.Embedding(num_users, mlp_emb_dim)
        self.item_emb_mlp = nn.Embedding(num_items, mlp_emb_dim)

        # MLP layers
        layers = []
        for in_size, out_size in zip(mlp_layers[:-1], mlp_layers[1:]):
            layers.append(nn.Linear(in_size, out_size))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        self.mlp = nn.Sequential(*layers)

        # Final layer: GMF output (embedding_dim) + MLP output (mlp_layers[-1])
        self.output_layer = nn.Linear(embedding_dim + mlp_layers[-1], 1)

        self._init_weights()

        # Ignore tokens setup
        ignore_tokens = {}
        if ignore_tokens_in_loss:
            for key, val in ignore_tokens_in_loss.items():
                if val:
                    tensor = torch.tensor(val, dtype=torch.int64)
                    ignore_tokens[key] = nn.Parameter(tensor, requires_grad=False)
        self.ignore_tokens_in_loss = nn.ParameterDict(ignore_tokens)

    def _init_weights(self) -> None:
        nn.init.normal_(self.user_emb_gmf.weight, std=1.0)
        nn.init.normal_(self.item_emb_gmf.weight, std=1.0)
        nn.init.normal_(self.user_emb_mlp.weight, std=1.0)
        nn.init.normal_(self.item_emb_mlp.weight, std=1.0)

        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()

        nn.init.xavier_uniform_(self.output_layer.weight)
        if self.output_layer.bias is not None:
            self.output_layer.bias.data.zero_()

    def _compute_scores(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """Compute NCF scores for user-item pairs.

        Args:
            users: [N] user indices
            items: [N] item indices

        Returns:
            scores: [N] raw scores (logits)
        """
        u_gmf = self.user_emb_gmf(users)  # [N, emb_dim]
        i_gmf = self.item_emb_gmf(items)  # [N, emb_dim]
        gmf_out = u_gmf * i_gmf  # [N, emb_dim]

        u_mlp = self.user_emb_mlp(users)  # [N, mlp_emb_dim]
        i_mlp = self.item_emb_mlp(items)  # [N, mlp_emb_dim]
        mlp_in = torch.cat([u_mlp, i_mlp], dim=-1)  # [N, mlp_layers[0]]
        mlp_out = self.mlp(mlp_in)  # [N, mlp_layers[-1]]

        combined = torch.cat([gmf_out, mlp_out], dim=-1)
        scores = self.output_layer(combined).squeeze(-1)  # [N]

        return scores

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Return user indices for loss computation."""
        return batch["user"].long()

    def _get_valid_mask(
        self, batch: Dict[str, Any], targets: torch.Tensor
    ) -> torch.Tensor:
        valid_mask = targets != self.pad_token

        for key, val in self.ignore_tokens_in_loss.items():
            if key in batch["data"]:
                valid_mask = valid_mask & ~torch.isin(batch["data"][key], val.data)

        return valid_mask

    def loss(self, outputs: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        """BCE loss with negative sampling."""
        users = outputs  # [B]
        targets = batch["data"][self.target_key].long()  # [B, seq_len]

        valid_mask = self._get_valid_mask(batch, targets)

        if not valid_mask.any():
            return self.user_emb_gmf.weight.sum() * 0.0

        batch_size, seq_len = targets.shape
        device = users.device

        users_exp = users.unsqueeze(1).expand(-1, seq_len)  # [B, seq_len]
        valid_users = users_exp[valid_mask]  # [num_pos]
        pos_items = targets[valid_mask]  # [num_pos]
        num_pos = pos_items.size(0)

        pos_scores = self._compute_scores(valid_users, pos_items)  # [num_pos]

        num_neg = num_pos * self.num_negatives
        neg_users = valid_users.repeat(self.num_negatives)  # [num_neg]
        neg_items = torch.randint(1, self.num_items, (num_neg,), device=device)

        pos_items_rep = pos_items.repeat(self.num_negatives)
        collision = neg_items == pos_items_rep
        neg_items = torch.where(collision, (neg_items + 1) % self.num_items, neg_items)
        neg_items = torch.clamp(neg_items, min=1)

        neg_scores = self._compute_scores(neg_users, neg_items)  # [num_neg]

        all_scores = torch.cat([pos_scores, neg_scores])
        all_labels = torch.cat(
            [torch.ones(num_pos, device=device), torch.zeros(num_neg, device=device)]
        )

        loss = nn.functional.binary_cross_entropy_with_logits(all_scores, all_labels)

        return loss

    def eval_forward(
        self, batch: Dict[str, Any], outputs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute logits for all items. Memory-optimized with chunking."""
        users = outputs if outputs is not None else batch["user"].long()
        batch_size = users.size(0)
        device = users.device

        u_gmf = self.user_emb_gmf(users)  # [B, emb_dim]
        u_mlp = self.user_emb_mlp(users)  # [B, mlp_emb_dim]

        all_i_gmf = self.item_emb_gmf.weight  # [V, emb_dim]
        all_i_mlp = self.item_emb_mlp.weight  # [V, mlp_emb_dim]

        chunk_size = 4096
        logits_list = []

        for start in range(0, self.num_items, chunk_size):
            end = min(start + chunk_size, self.num_items)
            chunk_i_gmf = all_i_gmf[start:end]  # [chunk, emb_dim]
            chunk_i_mlp = all_i_mlp[start:end]  # [chunk, mlp_emb_dim]
            chunk_len = end - start

            gmf_out = u_gmf.unsqueeze(1) * chunk_i_gmf.unsqueeze(0)

            u_mlp_exp = u_mlp.unsqueeze(1).expand(
                -1, chunk_len, -1
            )  # [B, chunk, mlp_emb_dim]
            i_mlp_exp = chunk_i_mlp.unsqueeze(0).expand(
                batch_size, -1, -1
            )  # [B, chunk, mlp_emb_dim]
            mlp_in = torch.cat(
                [u_mlp_exp, i_mlp_exp], dim=-1
            )  # [B, chunk, mlp_layers[0]]

            mlp_in_flat = mlp_in.view(-1, self.mlp_layers[0])
            mlp_out_flat = self.mlp(mlp_in_flat)  # [B*chunk, mlp_layers[-1]]
            mlp_out = mlp_out_flat.view(
                batch_size, chunk_len, -1
            )  # [B, chunk, mlp_layers[-1]]

            combined = torch.cat([gmf_out, mlp_out], dim=-1)  # [B, chunk, final_dim]
            chunk_logits = self.output_layer(combined).squeeze(-1)  # [B, chunk]
            logits_list.append(chunk_logits)

        logits = torch.cat(logits_list, dim=1)  # [B, V]
        return logits


class NCFBPRModel(NCFModel):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int,
        mlp_layers: List[int],
        target_key: str,
        pad_token: int = 0,
        dropout: float = 0.0,
        metrics: Optional[MetricCollection] = None,
        domain_dict_path: Optional[str] = None,
        item_domain_map_path: Optional[str] = None,
        ignore_tokens_in_loss: Optional[Dict[str, List[int]]] = None,
    ) -> None:
        super().__init__(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=embedding_dim,
            mlp_layers=mlp_layers,
            target_key=target_key,
            pad_token=pad_token,
            num_negatives=1,  # Not used in BPR loss
            dropout=dropout,
            metrics=metrics,
            domain_dict_path=domain_dict_path,
            item_domain_map_path=item_domain_map_path,
            ignore_tokens_in_loss=ignore_tokens_in_loss,
        )

    def loss(self, outputs: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        """BPR pairwise ranking loss."""
        users = outputs  # [B]
        targets = batch["data"][self.target_key].long()  # [B, seq_len]

        valid_mask = self._get_valid_mask(batch, targets)

        if not valid_mask.any():
            return self.user_emb_gmf.weight.sum() * 0.0

        batch_size, seq_len = targets.shape
        device = users.device

        users_exp = users.unsqueeze(1).expand(-1, seq_len)
        valid_users = users_exp[valid_mask]  # [N]
        pos_items = targets[valid_mask]  # [N]
        num_pairs = pos_items.size(0)

        neg_items = torch.randint(1, self.num_items, (num_pairs,), device=device)

        collision = neg_items == pos_items
        neg_items = torch.where(collision, (neg_items + 1) % self.num_items, neg_items)
        neg_items = torch.clamp(neg_items, min=1)

        pos_scores = self._compute_scores(valid_users, pos_items)  # [N]
        neg_scores = self._compute_scores(valid_users, neg_items)  # [N]

        loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()
        return loss
