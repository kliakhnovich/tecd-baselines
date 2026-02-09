from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics import MetricCollection

from src.models.base import BaseRecsysModel
from src.models.embeddings import EmbeddingFusion


class RelativeAttentionBias(nn.Module):
    def __init__(self, num_buckets: int, num_positions: int):
        super().__init__()
        self.num_buckets = num_buckets
        self.num_positions = num_positions
        self.weights = nn.Parameter(torch.empty(num_buckets).normal_(mean=0, std=0.02))

    def calculate_bias(self, positions: torch.Tensor, pad_token: int = 0):
        batch_size, seq_len = positions.size()

        padding_mask = positions == pad_token

        pos_diff = positions.unsqueeze(2) - positions.unsqueeze(1)
        pos_diff_abs = torch.abs(pos_diff)

        bucketed = torch.clamp(
            pos_diff_abs.long(),
            min=0,
            max=self.num_buckets - 1,
        )

        valid_pairs = (~padding_mask).unsqueeze(1) & (~padding_mask).unsqueeze(2)

        bias_matrix = torch.zeros(
            batch_size,
            seq_len,
            seq_len,
            device=positions.device,
            dtype=self.weights.dtype,
        )

        if valid_pairs.any():
            valid_indices = bucketed[valid_pairs]
            bias_matrix[valid_pairs] = self.weights[valid_indices]

        return bias_matrix.unsqueeze(1)


class HSTUAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.scale = self.head_dim**-0.5

        self.f1 = nn.Linear(d_model, 4 * d_model)
        self.f2 = nn.Linear(d_model, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, rab: Optional[torch.Tensor] = None
    ):
        batch_size, seq_len, _ = x.shape

        x_norm = self.norm1(x)
        u, v, q, k = F.silu(self.f1(x_norm)).chunk(4, dim=-1)

        u = u.view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        q = q.view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.nhead, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if rab is not None:
            scores = scores + rab

        if mask is not None:
            scores = scores.masked_fill(mask, 0.0)

        attn_weights = F.silu(scores)
        attn_output = torch.matmul(attn_weights, v)

        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.d_model)
        )
        u = u.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        attn_output = self.dropout(attn_output)
        output = self.norm2(attn_output) * u
        output = self.dropout(output)
        output = self.f2(output)

        return output


class HSTUBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.attention = HSTUAttention(d_model, nhead, dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, rab: Optional[torch.Tensor] = None
    ):
        return self.attention(x, mask, rab) + x


class HSTUModel(BaseRecsysModel):
    """Hierarchical Sequential Transduction Unit model.

    Uses causal language modeling for training:
        - At each position i, predict the token at position i+1
        - Loss is computed as cross-entropy over the sequence

    For evaluation:
        - Takes the last position's logits for next-item prediction
        - Compares against actual next items (targets)
    """

    def __init__(
        self,
        embedding_fusion: EmbeddingFusion,
        target_key: str,
        d_model: int,
        d_embedding: int,
        nhead: int,
        num_layers: int,
        dropout: float,
        max_len: int,
        loss: nn.Module,
        pad_token: int = 0,
        causal: bool = True,
        metrics: Optional[MetricCollection] = None,
        domain_dict_path: Optional[str] = None,
        item_domain_map_path: Optional[str] = None,
        ignore_tokens_in_loss: Optional[dict[str, int]] = {},
    ):
        self.vocab_size = embedding_fusion[target_key].num_embeddings

        super().__init__(
            pad_token=pad_token,
            vocab_size=self.vocab_size,
            metrics=metrics,
            domain_dict_path=domain_dict_path,
            item_domain_map_path=item_domain_map_path,
        )

        self.embedding_fusion = embedding_fusion
        self.target_key = target_key
        self.d_model = d_model
        self.causal = causal
        self.max_len = max_len

        self.rab_pos = RelativeAttentionBias(
            num_buckets=2 * max_len,
            num_positions=max_len,
        )

        self.hstu_layers = nn.ModuleList(
            [HSTUBlock(d_model, nhead, dropout) for _ in range(num_layers)]
        )

        ignore_tokens = {}
        for key, val in ignore_tokens_in_loss.items():
            if val:
                tensor = torch.tensor(val, dtype=torch.int64)
                ignore_tokens[key] = nn.Parameter(tensor, requires_grad=False)
        self.ignore_tokens_in_loss = nn.ParameterDict(ignore_tokens)

        self.embedding_projector = nn.Linear(d_embedding, d_model, bias=False)
        self.embedding_reverse_projector = nn.Linear(d_model, d_embedding, bias=False)

        self.output_projection = nn.Linear(d_embedding, self.vocab_size, bias=False)
        self.output_projection.weight = self.embedding_fusion.embeddings[
            target_key
        ].embedding.weight

        self.loss_fn = loss

    def _create_mask(self, data: Dict[str, torch.Tensor]):
        first_key = next(iter(data.keys()))
        pad_mask = data[first_key] == self.pad_token

        batch_size, seq_len = pad_mask.shape

        if self.causal:
            mask = torch.triu(
                torch.ones(seq_len, seq_len, device=pad_mask.device, dtype=torch.bool),
                diagonal=1,
            )
            mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
            mask = mask | pad_mask.unsqueeze(1)
        else:
            mask = pad_mask.unsqueeze(1).expand(-1, seq_len, -1)

        return mask.unsqueeze(1)

    def _encode(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Encode input sequence through HSTU layers, return all hidden states."""
        data = batch["data"]
        embedded = self.embedding_fusion(data)
        embedded = self.embedding_projector(embedded)

        batch_size, seq_len, _ = embedded.shape

        mask = self._create_mask(data)

        position_indices = torch.arange(1, seq_len + 1, device=embedded.device)
        position_indices = position_indices.unsqueeze(0).expand(batch_size, -1)

        pad_mask = data[next(iter(data.keys()))] == self.pad_token
        position_indices = position_indices.clone()
        position_indices[pad_mask] = self.pad_token

        rab = self.rab_pos.calculate_bias(position_indices, pad_token=self.pad_token)

        x = embedded
        for layer in self.hstu_layers:
            x = layer(x, mask, rab)

        x = self.embedding_reverse_projector(x)

        return x  # [batch_size, seq_len, d_embedding]

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Forward pass returning hidden states for all positions.

        Returns hidden states to avoid materializing
        the full [B, L, vocab_size] tensor during training.

        Returns:
            hidden_states: [batch_size, seq_len, d_model]
        """
        return self._encode(batch)

    def loss(self, outputs: torch.Tensor, batch: Dict[str, Any]) -> torch.Tensor:
        """Compute causal language modeling loss using ScalableCrossEntropyLoss.

        At position i, we predict the token at position i+1.
        """
        data = batch["data"]
        target_tokens = data[self.target_key]  # [B, seq_len]

        ignore_tokens_mask = torch.ones_like(target_tokens, dtype=torch.bool)
        for key, val in self.ignore_tokens_in_loss.items():
            ignore_tokens_mask &= ~torch.isin(data[key], val.data)

        hidden_states = outputs[:, :-1, :]  # [B, seq_len-1, d_model]
        shift_labels = target_tokens[:, 1:]  # [B, seq_len-1]
        ignore_tokens_mask = ignore_tokens_mask[:, 1:]  # [B, seq_len-1]

        x = hidden_states.reshape(
            -1, hidden_states.shape[-1]
        )  # [B*(seq_len-1), d_model]
        z = shift_labels.reshape(-1)  # [B*(seq_len-1)]

        y = self.embedding_fusion.embeddings[
            self.target_key
        ].embedding.weight  # [vocab_size, d_model]
        w = ignore_tokens_mask.reshape(-1).float()

        loss = self.loss_fn(x, y, z, w)
        return loss

    def eval_forward(
        self, batch: Dict[str, Any], outputs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Evaluation forward: return logits for next-item prediction.

        Returns only the LAST position's logits for ranking metrics.

        Returns:
            logits: [batch_size, vocab_size]
        """
        if outputs is not None:
            # outputs is hidden_states [B, seq_len, d_model]
            last_hidden = outputs[:, -1, :]  # [B, d_model]
        else:
            hidden_states = self._encode(batch)
            last_hidden = hidden_states[:, -1, :]  # [B, d_model]

        logits = self.output_projection(last_hidden)  # [B, vocab_size]
        return logits
