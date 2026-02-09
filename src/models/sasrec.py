from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torchmetrics import MetricCollection

from src.models.base import BaseRecsysModel
from src.models.embeddings import EmbeddingFusion


class SASRecModel(BaseRecsysModel):
    """Self-Attentive Sequential Recommendation model.

    Uses causal language modeling for training:
        - At each position i, predict the token at position i+1
        - Loss is computed using the provided loss_fn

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
        metrics: Optional[MetricCollection] = None,
        domain_dict_path: Optional[str] = None,
        item_domain_map_path: Optional[str] = None,
        ignore_tokens_in_loss: Optional[dict[str, int]] = {},
    ) -> None:
        self.vocab_size = embedding_fusion[target_key].num_embeddings

        super().__init__(
            pad_token=pad_token,
            vocab_size=self.vocab_size,
            metrics=metrics,
            domain_dict_path=domain_dict_path,
            item_domain_map_path=item_domain_map_path,
        )

        self.embedding_fusion = embedding_fusion
        self.d_embedding = d_embedding
        self.target_key = target_key
        self.d_model = d_model
        self.max_len = max_len

        ignore_tokens = {}
        for key, val in ignore_tokens_in_loss.items():
            if val:
                tensor = torch.tensor(val, dtype=torch.int64)
                ignore_tokens[key] = nn.Parameter(tensor, requires_grad=False)
        self.ignore_tokens_in_loss = nn.ParameterDict(ignore_tokens)

        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.embedding_projector = nn.Linear(d_embedding, d_model, bias=False)
        self.embedding_reverse_projector = nn.Linear(d_model, d_embedding, bias=False)

        self.pre_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.post_norm = nn.LayerNorm(self.d_model, eps=1e-6)
        self.pre_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation=nn.GELU(),
            layer_norm_eps=1e-6,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.register_buffer(
            "causal_mask",
            torch.triu(torch.full((max_len, max_len), float("-inf")), diagonal=1),
        )

        self.output_projection = nn.Linear(d_model, self.vocab_size, bias=False)
        self.output_projection.weight = self.embedding_fusion.embeddings[
            target_key
        ].embedding.weight

        self.loss_fn = loss

    def _create_padding_mask(self, data: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Create padding mask from first data key."""
        first_key = next(iter(data.keys()))
        pad_mask = data[first_key] == self.pad_token
        return pad_mask

    def _encode(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Encode input sequence through transformer, return all hidden states."""

        data = batch["data"]
        embedded = self.embedding_fusion(data)

        embedded = self.embedding_projector(embedded)
        batch_size, seq_len, _ = embedded.shape

        positions = torch.arange(seq_len - 1, -1, -1, device=embedded.device)
        positions = positions.clamp(max=self.max_len - 1)
        positions = positions.unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.pos_embedding(positions)

        pad_mask = self._create_padding_mask(data)
        pos_emb = pos_emb.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        embeddings = embedded + pos_emb
        embeddings = self.pre_dropout(embeddings)
        embeddings = self.pre_norm(embeddings)

        attn_mask = self.causal_mask[:seq_len, :seq_len]

        transformer_out = self.transformer_encoder(
            embeddings,
            mask=attn_mask,
            src_key_padding_mask=pad_mask,
            is_causal=True,
        )

        output = self.post_norm(transformer_out)
        output = self.embedding_reverse_projector(output)

        return output  # [batch_size, seq_len, d_model]

    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        """Forward pass returning hidden states for all positions.

        Returns hidden states (not logits) to avoid materializing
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
